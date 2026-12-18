//! Layer-1 (`GenericLaunchSpec`: `.ptx`/`.cubin`/`.fatbin`) and Layer-2
//! (`PieKernelVtable`: `.so` / static `rlib`) drop-in kernel runner for CUDA.
//!
//! Architectural invariants enforced here:
//! - Zero post-load allocations: all `CUmodule`s, `ZeroedSlab`s, and
//!   deduplicated `shared_plan_key` step-plan slabs are allocated once at
//!   `load()` inside [`LoadedPacks::load`].
//! - Zero bidirectional coupling: kernels borrow engine handles (`stream`,
//!   `cublaslt_handle`, `comm_view`, device metadata) strictly via [`PieBackendHandles`].
//! - Capture-policing gate: `CaptureSafe` Layer-2 `.so` plugins are verified
//!   at `load()` under `cudaStreamCaptureModeThreadLocal`, rejecting any
//!   plugin that calls `cudaMalloc` or host-blocking ops inside `enqueue()`.
//! - Internal CUDA Graph node patching: Layer-1 kernels using `offset_ptr` or
//!   `live_rows` stay `CaptureSafe`; their `CUgraphNode` handles are recorded
//!   during `Graph::capture` and patched via `cuGraphExecKernelNodeSetParams_v2`
//!   before `cudaGraphLaunch`.

#![allow(unsafe_code)]

use std::collections::HashMap;
use std::ffi::{CString, c_void};
use std::path::Path;

use pie_kernel_abi::loader::{KernelPlugin, PluginRegistry};
use pie_kernel_abi::{
    PIE_TENSOR_FLAG_CONTIGUOUS, PIE_TENSOR_FLAG_MUTABLE, PieAttr, PieBackendHandles,
    PieBackendKind, PieCommView, PieDtype, PieEnqueueCtx, PiePlanRequest, PiePlanResult,
    PiePrepareCtx, PieStatus, PieTensorView,
};
use poem_exec::KernelError;
#[cfg(feature = "device")]
use poem_ir::kernel::BlasGemmKind;
use poem_ir::{
    Binding, BoundAttr, BoundCall, ConcreteLaunchPlan, CoverId, Dtype, ExecCapability,
    GenericLaunchSpec, KernelImpl, KernelSpec, PatternSpec, PoemConfigureSpec, Realization, Trace,
};
#[cfg(feature = "device")]
use poem_ir::{LaunchArg, LaunchPass, PassOp, ValueId};

/// Borrow the backend BLAS handle (`cublasHandle_t` on CUDA, `hipblasHandle_t` on ROCm).
fn blas_handle(ctx: &crate::kernels_cuda::Ctx, op: &'static str) -> *mut c_void {
    #[cfg(not(feature = "rocm"))]
    {
        ctx.cublas(op).unwrap_or(core::ptr::null_mut())
    }
    #[cfg(feature = "rocm")]
    {
        ctx.blas(op).unwrap_or(core::ptr::null_mut())
    }
}

use crate::device::Context;
use crate::device::alloc::{Buffer, Pinned};
use crate::error::{Fault, Result};
use crate::run::Run;

/// Static device metadata copied once at `load()` into [`PieBackendHandles`]
/// and `DevSnapshot` for `configure(call, dev)`.
#[derive(Debug, Clone, Copy, Default)]
pub struct DeviceMeta {
    pub ordinal: i32,
    pub sm_count: u32,
    pub sm_arch: u32,
    pub sm_major: u32,
    pub sm_minor: u32,
    pub max_smem: u32,
    pub max_smem_optin: u32,
    /// The device profile's measured `[rates] launch_ns` / `cached_gbps`,
    /// handed to `configure(call, dev)` as `dev.launch_ns` / `dev.cached_gbps`.
    pub launch_ns: Option<u32>,
    pub cached_gbps: Option<f64>,
    /// The loaded profile's `kernel.elemwise.rows_vec`, handed to
    /// `configure(call, dev)` as `dev.rows_vec`.
    pub rows_vec: bool,
    /// Canonical `kernels_cuda::jit::Features::tcgen05` (SM 10.x / 11.0 + NVRTC >= 12.9).
    pub tcgen05: bool,
    /// Canonical `kernels_cuda::jit::Features::warp_block_scale` (SM 12.x + NVRTC >= 12.9).
    pub warp_block_scale: bool,
    /// Maximum supported 1D CTA cluster size on this device (`1` on pre-SM90, `8` on SM12x, up to `16` on SM90/SM10x).
    pub max_cluster: u32,
}

#[cfg(all(feature = "cuda", not(feature = "rocm")))]
const fn cuda_max_cluster(sm_major: u32, sm_count: u32, tcgen05: bool) -> u32 {
    if sm_major < 9 {
        1
    } else if sm_major == 12 {
        8
    } else if tcgen05 {
        if sm_count >= 16 { 16 } else { 8 }
    } else if sm_major == 9 {
        if sm_count >= 128 { 16 } else { 8 }
    } else {
        8
    }
}

/// Slot name tables for one symbol pattern so Layer-1 `LaunchArg`s resolve by
/// name into positional `BoundCall` indices.
#[derive(Debug, Clone, Default)]
#[cfg_attr(not(feature = "device"), allow(dead_code))]
pub(crate) struct SlotNames {
    pub(crate) ins: Vec<String>,
    pub(crate) outs: Vec<String>,
    pub(crate) attrs: Vec<String>,
}

/// One resolved `CUfunction` with its per-function driver attributes tracked
/// alongside the owning [`LoadedModule`] (invalidated automatically on unload).
#[cfg(feature = "device")]
struct LoadedFunc {
    func: crate::device::dr::CUfunction,
    #[cfg(not(feature = "rocm"))]
    configured_smem: std::sync::atomic::AtomicU32,
    #[cfg(not(feature = "rocm"))]
    wide_cluster: std::sync::atomic::AtomicBool,
}

#[cfg(feature = "device")]
impl LoadedFunc {
    fn new(func: crate::device::dr::CUfunction, configured_smem: u32, wide_cluster: bool) -> Self {
        #[cfg(feature = "rocm")]
        let _ = (configured_smem, wide_cluster);
        Self {
            func,
            #[cfg(not(feature = "rocm"))]
            configured_smem: std::sync::atomic::AtomicU32::new(configured_smem),
            #[cfg(not(feature = "rocm"))]
            wide_cluster: std::sync::atomic::AtomicBool::new(wide_cluster),
        }
    }

    #[cfg(not(feature = "rocm"))]
    fn configured_smem(&self) -> u32 {
        self.configured_smem
            .load(std::sync::atomic::Ordering::Acquire)
    }

    #[cfg(not(feature = "rocm"))]
    fn ensure_smem(
        &self,
        entry: &str,
        needed: u32,
        capturing: bool,
    ) -> std::result::Result<(), KernelError> {
        use crate::device::dr;
        if needed <= 48 * 1024 || self.configured_smem() >= needed {
            return Ok(());
        }
        if capturing {
            return Err(KernelError::Backend {
                op: "poem_launch",
                detail: format!(
                    "dynamic smem ({needed} B) for `{entry}` was not configured before graph capture"
                ),
            });
        }
        // SAFETY: `self.func` is a live `CUfunction` owned by `LoadedPacks`.
        let acode = unsafe {
            dr::cuFuncSetAttribute(
                self.func,
                dr::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                needed as i32,
            )
        };
        if acode != dr::CUresult::CUDA_SUCCESS {
            return Err(KernelError::Backend {
                op: "poem_launch",
                detail: format!(
                    "cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES={needed}) for `{entry}` failed with {acode:?}"
                ),
            });
        }
        self.configured_smem
            .fetch_max(needed, std::sync::atomic::Ordering::Release);
        Ok(())
    }

    #[cfg(not(feature = "rocm"))]
    fn ensure_wide_cluster(
        &self,
        entry: &str,
        capturing: bool,
    ) -> std::result::Result<(), KernelError> {
        use crate::device::dr;
        if self.wide_cluster.load(std::sync::atomic::Ordering::Acquire) {
            return Ok(());
        }
        if capturing {
            return Err(KernelError::Backend {
                op: "poem_launch",
                detail: format!(
                    "wide cluster attribute for `{entry}` was not configured before graph capture"
                ),
            });
        }
        // SAFETY: `self.func` is a live `CUfunction` owned by `LoadedPacks`.
        let acode = unsafe {
            dr::cuFuncSetAttribute(
                self.func,
                dr::CUfunction_attribute::CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED,
                1,
            )
        };
        if acode != dr::CUresult::CUDA_SUCCESS {
            return Err(KernelError::Backend {
                op: "poem_launch",
                detail: format!(
                    "cuFuncSetAttribute(NON_PORTABLE_CLUSTER_SIZE_ALLOWED) for `{entry}` failed with {acode:?}"
                ),
            });
        }
        self.wide_cluster
            .store(true, std::sync::atomic::Ordering::Release);
        Ok(())
    }
}

/// Loaded CUDA driver module + resolved `CUfunction` handles for one Layer-1 binary.
#[cfg(feature = "device")]
struct LoadedModule {
    module: crate::device::dr::CUmodule,
    funcs: HashMap<String, LoadedFunc>,
}

/// A dynamic entry the size-only walk deferred: `(module key, source path,
/// arch-accelerated, entry, dynamic smem, wide cluster)`.
#[cfg(feature = "device")]
type DeferredEntry = (String, String, bool, String, u32, bool);

#[cfg(feature = "device")]
impl Drop for LoadedModule {
    fn drop(&mut self) {
        // A batched source's module is held by its first entry's slot; the
        // other entries' slots hold a null handle and unload nothing.
        if !self.module.is_null() {
            // SAFETY: module came from `cuModuleLoadData` and is unloaded once.
            unsafe {
                let _ = crate::device::dr::cuModuleUnload(self.module);
            }
        }
    }
}

/// Deduplicated per-step plan slab (`shared_plan_key`) allocated once at `load()`.
struct StepPlanSlab {
    plugin_key: String,
    host: Option<Pinned>,
    device: Option<Buffer>,
    host_bytes: usize,
    device_bytes: usize,
}

/// Opaque plan state returned by `PieKernelVtable::plan()` for one cover.
struct PlanState {
    ptr: *mut c_void,
    destroy: Option<pie_kernel_abi::PieDestroyFn>,
}

impl Drop for PlanState {
    fn drop(&mut self) {
        if !self.ptr.is_null()
            && let Some(destroy) = self.destroy
        {
            // SAFETY: `ptr` was returned by `plan()` and is freed once here.
            unsafe { destroy(self.ptr) };
        }
    }
}

#[cfg(feature = "device")]
struct SeqKvMetaSlot {
    host: Pinned,
    device: Buffer,
    last_meta: Option<crate::layout_abi::PieSeqKvMeta>,
}

#[cfg(feature = "device")]
type PreparedStepWriter = (u64, u32, u32, bool, u64, u64, u32);

#[cfg(feature = "device")]
type ConfiguredPlanKey = (u32, u32, u32, u64);

/// How `IN_AUX` / `KV_K` / `KV_V` resolve a KV cache slot for direct primitive dispatch.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(any(not(feature = "device"), feature = "rocm"), allow(dead_code))]
pub(crate) enum KvPoolMode {
    /// Fire-wide absolute tables when `absolute_base()`, else window-sliced (`attn.paged`, `attn.selected`).
    #[default]
    Auto,
    /// Window-sliced `page_indptr` / `last_page_lens` (`run.pool(vid)`).
    Windowed,
    /// Whole-fire `page_indptr` / `last_page_lens` (`run.pool_whole(vid)`), refusing gathered seats.
    Whole,
}

/// Optional runtime side-channels for direct primitive `.poem` dispatch via
/// [`LoadedPacks::try_dispatch_primitive`].
#[derive(Debug, Default, Clone, Copy)]
#[cfg_attr(not(feature = "device"), allow(dead_code))]
pub(crate) struct PrimitiveMeta {
    pub(crate) kv_cache: Option<poem_ir::ValueId>,
    pub(crate) kv_pool_mode: KvPoolMode,
    pub(crate) state_cache: Option<poem_ir::ValueId>,
    pub(crate) ragged_slot: Option<poem_ir::ValueId>,
    pub(crate) ragged_indptr_ptr: u64,
    pub(crate) expert_bank: Option<poem_ir::ValueId>,
    pub(crate) mask_bits_ptr: u64,
    pub(crate) grid_bases: [u32; 2],
    pub(crate) unwindowed: bool,
    pub(crate) extra_key: u64,
    pub(crate) extra_ptr: u64,
    pub(crate) kv_slab: Option<(u64, u64, u64, i64)>,
    pub(crate) live_rows: u32,
}

#[cfg(feature = "device")]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct PrimitivePlanKey {
    spec_idx: usize,
    bucket_rows: u32,
    fan: u32,
    shape_hash: u64,
    extra_key: u64,
}

#[cfg(feature = "device")]
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Aligned64([u8; 64]);

/// 64-byte-aligned kernel parameter packer supporting 4B/8B scalars & pointers,
/// 56B by-value `PieStateRows`, and 128B (64B-aligned) CUDA `CUtensorMap`.
#[cfg(feature = "device")]
struct ParamPack {
    blocks: Vec<Aligned64>,
    len: usize,
    offsets: Vec<usize>,
}

#[cfg(feature = "device")]
impl ParamPack {
    fn with_capacity(n_params: usize) -> Self {
        Self {
            blocks: Vec::with_capacity(n_params.max(1).div_ceil(8)),
            len: 0,
            offsets: Vec::with_capacity(n_params),
        }
    }

    fn push_bytes(&mut self, bytes: &[u8], align: usize) {
        let align = align.clamp(1, 64);
        debug_assert!(align.is_power_of_two());
        let off = (self.len + align - 1) & !(align - 1);
        let end = off + bytes.len();
        let need_blocks = end.div_ceil(64);
        if self.blocks.len() < need_blocks {
            self.blocks.resize(need_blocks, Aligned64([0u8; 64]));
        }
        if !bytes.is_empty() {
            // SAFETY: `self.blocks` has `need_blocks * 64 >= end` writable bytes
            // and `bytes` is a non-overlapping slice of `bytes.len()` readable bytes.
            unsafe {
                core::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    self.blocks.as_mut_ptr().cast::<u8>().add(off),
                    bytes.len(),
                );
            }
        }
        self.len = end;
        self.offsets.push(off);
    }

    fn push_u32(&mut self, v: u32) {
        self.push_bytes(&v.to_le_bytes(), 4);
    }

    fn push_i32(&mut self, v: i32) {
        self.push_bytes(&v.to_le_bytes(), 4);
    }

    fn push_f32(&mut self, v: f32) {
        self.push_bytes(&v.to_le_bytes(), 4);
    }

    fn push_u64(&mut self, v: u64) {
        self.push_bytes(&v.to_le_bytes(), 8);
    }

    fn push_state_rows(&mut self, rows: &crate::kernels_cuda::StateRows) {
        // SAFETY: `StateRows` is `#[repr(C)]` plain-data (56 bytes, 8B-aligned),
        // binary-identical to `PieStateRows`.
        let bytes = unsafe {
            core::slice::from_raw_parts(
                (rows as *const crate::kernels_cuda::StateRows).cast::<u8>(),
                core::mem::size_of::<crate::kernels_cuda::StateRows>(),
            )
        };
        self.push_bytes(bytes, 8);
    }

    #[cfg(all(feature = "cuda", not(feature = "rocm")))]
    fn push_tma_map(&mut self, raw: &[u64; 16]) {
        // SAFETY: `[u64; 16]` is 128 plain-data bytes representing `CUtensorMap`.
        let bytes = unsafe {
            core::slice::from_raw_parts(
                raw.as_ptr().cast::<u8>(),
                core::mem::size_of::<[u64; 16]>(),
            )
        };
        self.push_bytes(bytes, 64);
    }

    fn as_ptrs(&mut self) -> Vec<*mut c_void> {
        let base = self.blocks.as_mut_ptr().cast::<u8>();
        self.offsets
            .iter()
            .map(|&off| {
                // SAFETY: every offset was recorded inside `self.blocks` (never reallocated after).
                unsafe { base.add(off).cast::<c_void>() }
            })
            .collect()
    }
}

/// Number of concurrent per-stream `step_prepare` plan slots carved inside
/// `ctx.scratch_stream("poem.step_plan.pool")` so multi-window / alternating
/// layers reuse prepared plans while unseen serving keys never decline on late
/// buffer allocation.
#[cfg(feature = "device")]
const STEP_PLAN_SLOTS: usize = 8;

#[cfg(feature = "device")]
#[derive(Clone, Copy, Default)]
struct PlanResources {
    step_plan: Option<(u64, usize)>,
    scratch_ptr: u64,
    zeroed_ptr: u64,
}

#[cfg(feature = "device")]
#[derive(Default)]
struct StepPlanPoolState {
    slot_of: HashMap<(u64, String), usize>,
    next_slot: HashMap<u64, usize>,
    written: HashMap<(u64, usize), (String, PreparedStepWriter)>,
}

/// Runtime container of all loaded Layer-1 binaries, v6 `.poem` `configure(call, dev)`
/// plans/JIT modules, and Layer-2 `.so`/static plugins for one loaded [`crate::serve::Shell`].
pub struct LoadedPacks {
    specs: Vec<KernelSpec>,
    /// Index into `self.specs` for every non-`fused.*` primitive `PoemConfigure` spec.
    primitive_specs: HashMap<String, usize>,
    slots: HashMap<String, SlotNames>,
    registry: PluginRegistry,
    #[cfg(feature = "device")]
    modules: HashMap<String, LoadedModule>,
    /// Template/variant NVRTC/HIPRTC modules compiled on demand during pre-serving
    /// `sizing::active()` walks (never during graph capture or live serving),
    /// keyed by `(mod_key, entry)`.
    #[cfg(feature = "device")]
    dynamic_modules: std::sync::Mutex<HashMap<(String, String), LoadedModule>>,
    /// Whether the size-only walk defers dynamic entries to one compile a
    /// source (`begin_deferring` / `flush_deferred`).
    #[cfg(feature = "device")]
    deferring: std::sync::atomic::AtomicBool,
    /// The entries the size-only walk asked for and did not compile:
    /// `(module key, source path, arch-accelerated, entry, dynamic smem)`.
    #[cfg(feature = "device")]
    deferred: std::sync::Mutex<Vec<DeferredEntry>>,
    /// Dynamic entries that failed compilation or ROCm scratch-spill checks,
    /// cached so later walks decline cleanly to non-scratch fallbacks instead
    /// of retrying or failing the model load.
    #[cfg(feature = "device")]
    failed_dynamic_entries: std::sync::Mutex<std::collections::HashSet<(String, String)>>,
    /// Every entry each `.poem` source unit's load-time covers ask for (by
    /// module key, with its dynamic shared memory), gathered before they
    /// load, so a unit compiles once with all of them rather than once more
    /// as each cover adds one.
    #[cfg(feature = "device")]
    unit_entries: HashMap<String, HashMap<String, u32>>,
    /// Materialized `configure(call, dev)` plans cached by `(cover_id, bucket_rows, fan, mode_hash)`.
    #[cfg(feature = "device")]
    configured_plans: std::sync::Mutex<HashMap<ConfiguredPlanKey, Option<ConcreteLaunchPlan>>>,
    /// Last `(stage_ptr, lane_offset, lanes, gathered, capture_epoch, stream)`
    /// written into each `prep.key` slab during the current step (cleared at `prepare_step`).
    #[cfg(feature = "device")]
    prepared_step_keys: std::sync::Mutex<HashMap<String, PreparedStepWriter>>,
    /// Dynamically grown per-step device plan slabs for direct primitive
    /// (`attn.paged` etc.) dispatch, one per `(prep.key, stream)`: a body
    /// forked across streams runs attention regions concurrently, and a shared
    /// slab let one stream's `step_prepare` rewrite the plan another stream's
    /// worker was reading (rows and splits of the wrong window: an illegal
    /// address).
    #[cfg(feature = "device")]
    dynamic_step_plans: std::sync::Mutex<HashMap<(String, u64), Buffer>>,
    /// High-water 256-byte-aligned stride for `ctx.scratch_stream("poem.step_plan.pool")`.
    #[cfg(feature = "device")]
    step_plan_stride: std::sync::atomic::AtomicUsize,
    /// Per-stream slot assignment and step-local writer tracking for `poem.step_plan.pool`.
    #[cfg(feature = "device")]
    step_plan_pool_state: std::sync::Mutex<StepPlanPoolState>,
    /// Dynamically grown ephemeral scratch slab for direct primitive dispatch,
    /// one per stream, for the same reason: split-KV counters and partials are
    /// window-relative rows, so two streams sharing one slab collide.
    #[cfg(feature = "device")]
    dynamic_scratch: std::sync::Mutex<HashMap<u64, Buffer>>,
    /// Dynamically grown zeroed slabs keyed by `(spec_idx, stream)` as a
    /// standalone fallback when no placed arena owns `ctx.scratch_stream_zeroed`.
    #[cfg(feature = "device")]
    dynamic_zeroed: std::sync::Mutex<HashMap<(usize, u64), Buffer>>,
    /// Replaced dynamic plan/scratch buffers retained until `LoadedPacks::drop`
    /// so earlier captured CUDA/HIP Graphs that baked their device addresses
    /// never suffer a use-after-free when a larger bucket grows the active slab.
    #[cfg(feature = "device")]
    retired_slabs: std::sync::Mutex<Vec<Buffer>>,
    /// Fire-wide stream-ordered `PieSeqKvMeta` buffers keyed by KV table index
    /// (constant device addresses safe for CUDA Graph capture & replay).
    #[cfg(feature = "device")]
    seq_kv_meta_fire: std::sync::Mutex<HashMap<u32, SeqKvMetaSlot>>,
    /// Ring of stream-ordered `PieSeqKvMeta` slots for eager / gathered multi-window fires.
    #[cfg(feature = "device")]
    seq_kv_meta_eager: std::sync::Mutex<Vec<SeqKvMetaSlot>>,
    #[cfg(feature = "device")]
    seq_kv_meta_cursor: std::sync::atomic::AtomicUsize,
    /// Cached primitive `configure(call, dev)` launch plans keyed by [`PrimitivePlanKey`].
    #[cfg(feature = "device")]
    primitive_plans: std::sync::RwLock<HashMap<PrimitivePlanKey, Option<ConcreteLaunchPlan>>>,
    /// Counter of `attn.paged` calls dispatched through Tier-1 `.poem` `PoemConfigure`.
    attn_paged_dispatches: std::sync::atomic::AtomicU64,
    /// Persistent zeroed device slabs keyed by `spec_idx`.
    zeroed_slabs: HashMap<usize, Buffer>,
    /// Deduplicated per-step host/device plan slabs keyed by `shared_plan_key`.
    step_plans: HashMap<String, StepPlanSlab>,
    /// Per-cover plan state returned by Layer-2 `plan()`, keyed by `CoverId.0`.
    plan_states: HashMap<u32, PlanState>,
    #[cfg(feature = "device")]
    allow_overlays: bool,
    #[cfg(feature = "device")]
    tuning: crate::kernels_cuda::tuning::Tuning,
    device: DeviceMeta,
}

// SAFETY: `LoadedPacks` is owned by a single `Shell` (bound to one CUDA device thread)
// and all driver handles / plugin pointers are freed on `Drop`.
unsafe impl Send for LoadedPacks {}
// SAFETY: shared references to `LoadedPacks` only read immutable lookup tables and
// pass raw device handles to the stream-serialized engine dispatch path.
unsafe impl Sync for LoadedPacks {}

impl Default for LoadedPacks {
    fn default() -> Self {
        Self {
            specs: Vec::new(),
            primitive_specs: HashMap::new(),
            slots: HashMap::new(),
            registry: PluginRegistry::new(),
            #[cfg(feature = "device")]
            modules: HashMap::new(),
            #[cfg(feature = "device")]
            dynamic_modules: std::sync::Mutex::new(HashMap::new()),
            #[cfg(feature = "device")]
            deferring: std::sync::atomic::AtomicBool::new(false),
            #[cfg(feature = "device")]
            deferred: std::sync::Mutex::new(Vec::new()),
            #[cfg(feature = "device")]
            failed_dynamic_entries: std::sync::Mutex::new(std::collections::HashSet::new()),
            #[cfg(feature = "device")]
            unit_entries: HashMap::new(),
            #[cfg(feature = "device")]
            configured_plans: std::sync::Mutex::new(HashMap::new()),
            #[cfg(feature = "device")]
            prepared_step_keys: std::sync::Mutex::new(HashMap::new()),
            #[cfg(feature = "device")]
            dynamic_step_plans: std::sync::Mutex::new(HashMap::new()),
            #[cfg(feature = "device")]
            step_plan_stride: std::sync::atomic::AtomicUsize::new(0),
            #[cfg(feature = "device")]
            step_plan_pool_state: std::sync::Mutex::new(StepPlanPoolState::default()),
            #[cfg(feature = "device")]
            dynamic_scratch: std::sync::Mutex::new(HashMap::new()),
            #[cfg(feature = "device")]
            dynamic_zeroed: std::sync::Mutex::new(HashMap::new()),
            #[cfg(feature = "device")]
            retired_slabs: std::sync::Mutex::new(Vec::new()),
            #[cfg(feature = "device")]
            seq_kv_meta_fire: std::sync::Mutex::new(HashMap::new()),
            #[cfg(feature = "device")]
            seq_kv_meta_eager: std::sync::Mutex::new(Vec::new()),
            #[cfg(feature = "device")]
            seq_kv_meta_cursor: std::sync::atomic::AtomicUsize::new(0),
            #[cfg(feature = "device")]
            primitive_plans: std::sync::RwLock::new(HashMap::new()),
            attn_paged_dispatches: std::sync::atomic::AtomicU64::new(0),
            zeroed_slabs: HashMap::new(),
            step_plans: HashMap::new(),
            plan_states: HashMap::new(),
            #[cfg(feature = "device")]
            allow_overlays: true,
            #[cfg(feature = "device")]
            tuning: crate::kernels_cuda::tuning::Tuning::DEFAULT,
            device: DeviceMeta::default(),
        }
    }
}

impl LoadedPacks {
    /// Loads every Layer-1 binary, v6 `.poem` `configure(call, dev)` CUDA source,
    /// and Layer-2 `.so` plugin referenced by `trace.covers` once at `load()`,
    /// allocates all persistent `ZeroedSlab` and deduplicated `shared_plan_key`
    /// step-plan buffers, runs Phase-1 `plan()` and the
    /// `cudaStreamCaptureModeThreadLocal` capture-policing gate!
    pub fn load(
        device: &Context,
        trace: &Trace,
        patterns: &[PatternSpec],
        specs: &[KernelSpec],
    ) -> Result<Self> {
        Self::load_with_rates(device, trace, patterns, specs, None, None)
    }

    /// [`Self::load`] with the device profile's measured launch overhead
    /// (ns) and cached read rate (GB/s), which `configure(call, dev)` reads
    /// as `dev.launch_ns` / `dev.cached_gbps` (`None` where unmeasured).
    /// The measured rates this load handed `configure(call, dev)`.
    #[must_use]
    pub fn device_rates(&self) -> (Option<u32>, Option<f64>) {
        (self.device.launch_ns, self.device.cached_gbps)
    }

    pub fn load_with_rates(
        device: &Context,
        trace: &Trace,
        patterns: &[PatternSpec],
        specs: &[KernelSpec],
        launch_ns: Option<u32>,
        cached_gbps: Option<f64>,
    ) -> Result<Self> {
        Self::load_with_rates_and_overlays(
            device,
            trace,
            patterns,
            specs,
            launch_ns,
            cached_gbps,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn load_with_rates_and_overlays(
        device: &Context,
        trace: &Trace,
        patterns: &[PatternSpec],
        specs: &[KernelSpec],
        launch_ns: Option<u32>,
        cached_gbps: Option<f64>,
        allow_overlays: bool,
    ) -> Result<Self> {
        #[cfg(not(feature = "device"))]
        let _ = allow_overlays;
        let (cc_major, cc_minor) = device.capability();
        let dev_props = device.device();
        let sm_major = u32::try_from(cc_major).unwrap_or(0);
        let sm_minor = u32::try_from(cc_minor).unwrap_or(0);
        #[cfg(all(feature = "cuda", not(feature = "rocm")))]
        let (tcgen05, warp_block_scale, max_cluster) = {
            let arch = format!("sm_{sm_major}{sm_minor}");
            let nvrtc_ver = crate::kernels_cuda::jit::nvrtc::version()
                .unwrap_or(crate::kernels_cuda::jit::Toolchain::ANY);
            let feats = crate::kernels_cuda::jit::Features::of(&arch, nvrtc_ver);
            (
                feats.tcgen05,
                feats.warp_block_scale,
                cuda_max_cluster(sm_major, dev_props.num_sm, feats.tcgen05),
            )
        };
        #[cfg(not(all(feature = "cuda", not(feature = "rocm"))))]
        let (tcgen05, warp_block_scale, max_cluster) = (false, false, 1u32);
        let meta = DeviceMeta {
            ordinal: device.ordinal(),
            sm_count: dev_props.num_sm,
            sm_arch: sm_major * 10 + sm_minor,
            sm_major,
            sm_minor,
            max_smem: dev_props.max_smem_per_sm,
            max_smem_optin: dev_props.max_smem_per_block_optin,
            launch_ns,
            cached_gbps,
            rows_vec: device.ctx().tuning().rows_vec(),
            tcgen05,
            warp_block_scale,
            max_cluster,
        };
        let mut packs = Self {
            specs: specs.to_vec(),
            primitive_specs: HashMap::new(),
            slots: HashMap::new(),
            registry: PluginRegistry::new(),
            #[cfg(feature = "device")]
            modules: HashMap::new(),
            #[cfg(feature = "device")]
            dynamic_modules: std::sync::Mutex::new(HashMap::new()),
            #[cfg(feature = "device")]
            deferring: std::sync::atomic::AtomicBool::new(false),
            #[cfg(feature = "device")]
            deferred: std::sync::Mutex::new(Vec::new()),
            #[cfg(feature = "device")]
            failed_dynamic_entries: std::sync::Mutex::new(std::collections::HashSet::new()),
            #[cfg(feature = "device")]
            unit_entries: HashMap::new(),
            #[cfg(feature = "device")]
            configured_plans: std::sync::Mutex::new(HashMap::new()),
            #[cfg(feature = "device")]
            prepared_step_keys: std::sync::Mutex::new(HashMap::new()),
            #[cfg(feature = "device")]
            dynamic_step_plans: std::sync::Mutex::new(HashMap::new()),
            #[cfg(feature = "device")]
            step_plan_stride: std::sync::atomic::AtomicUsize::new(0),
            #[cfg(feature = "device")]
            step_plan_pool_state: std::sync::Mutex::new(StepPlanPoolState::default()),
            #[cfg(feature = "device")]
            dynamic_scratch: std::sync::Mutex::new(HashMap::new()),
            #[cfg(feature = "device")]
            dynamic_zeroed: std::sync::Mutex::new(HashMap::new()),
            #[cfg(feature = "device")]
            retired_slabs: std::sync::Mutex::new(Vec::new()),
            #[cfg(feature = "device")]
            seq_kv_meta_fire: std::sync::Mutex::new(HashMap::new()),
            #[cfg(feature = "device")]
            seq_kv_meta_eager: std::sync::Mutex::new(Vec::new()),
            #[cfg(feature = "device")]
            seq_kv_meta_cursor: std::sync::atomic::AtomicUsize::new(0),
            #[cfg(feature = "device")]
            primitive_plans: std::sync::RwLock::new(HashMap::new()),
            attn_paged_dispatches: std::sync::atomic::AtomicU64::new(0),
            zeroed_slabs: HashMap::new(),
            step_plans: HashMap::new(),
            plan_states: HashMap::new(),
            #[cfg(feature = "device")]
            allow_overlays,
            #[cfg(feature = "device")]
            tuning: device.ctx().tuning(),
            device: meta,
        };
        for p in patterns {
            packs
                .slots
                .entry(p.symbol.clone())
                .or_insert_with(|| SlotNames {
                    ins: p.ins.clone(),
                    outs: p.outs.clone(),
                    attrs: p.attrs.clone(),
                });
        }
        for (idx, spec) in specs.iter().enumerate() {
            if !spec.ins.is_empty() || !spec.outs.is_empty() || !spec.attrs.is_empty() {
                packs
                    .slots
                    .entry(spec.symbol.clone())
                    .or_insert_with(|| SlotNames {
                        ins: spec.ins.clone(),
                        outs: spec.outs.clone(),
                        attrs: spec.attrs.clone(),
                    });
            }
            if !spec.symbol.starts_with("fused.")
                && matches!(spec.impl_, KernelImpl::PoemConfigure(_))
            {
                packs
                    .primitive_specs
                    .entry(spec.symbol.clone())
                    .or_insert(idx);
            }
        }
        // Canonical slot names fallback for direct primitive `attn.paged` PoemConfigure dispatch
        // until `attn.poem` declares `ins`/`outs`/`attrs` directly.
        packs
            .slots
            .entry("attn.paged".to_owned())
            .or_insert_with(|| SlotNames {
                ins: vec!["q".into(), "kv".into(), "sinks".into()],
                outs: vec!["out".into(), "lse".into()],
                attrs: vec![
                    "head_dim".into(),
                    "q_heads".into(),
                    "kv_heads".into(),
                    "window".into(),
                    "causal".into(),
                    "sm_scale".into(),
                    "softcap".into(),
                    "max_lanes".into(),
                    "k_page_stride_elems".into(),
                    "v_page_stride_elems".into(),
                    "is_decode".into(),
                    "hnd_layout".into(),
                    "has_mask".into(),
                    "chunk_floor_tokens".into(),
                    "ahead".into(),
                ],
            });

        // Collect all unique spec indices referenced by covers in `trace`.
        let mut referenced_specs: std::collections::BTreeSet<usize> = Default::default();
        for cover in &trace.covers {
            for cand in &cover.candidates {
                if let Binding::Pack(bid) = cand.binding {
                    referenced_specs.insert(bid.0 as usize);
                }
            }
        }

        for spec_idx in referenced_specs {
            let Some(spec) = specs.get(spec_idx) else {
                continue;
            };
            packs.prepare_impl_at_load(spec_idx, spec, &spec.impl_)?;
        }

        #[cfg(feature = "device")]
        {
            packs.unit_entries = packs.poem_unit_entries(trace, specs);
        }

        // Phase-1 `plan()` + Capture-Policing Gate for Layer-2 `.so` plugins,
        // and load-time `configure(call, dev)` + NVRTC JIT for v6 `.poem` specs.
        for (ci, cover) in trace.covers.iter().enumerate() {
            for cand in &cover.candidates {
                let Binding::Pack(bid) = cand.binding else {
                    continue;
                };
                let Some(spec) = specs.get(bid.0 as usize) else {
                    continue;
                };
                let Some(call) = cand.call.as_ref() else {
                    continue;
                };
                packs.plan_cover_so_plugins(device, ci as u32, cand, spec, call, &spec.impl_)?;
                #[cfg(feature = "device")]
                if let KernelImpl::PoemConfigure(cfg) = &spec.impl_ {
                    packs.preload_poem_configure_cover(trace, bid.0 as usize, call, cfg)?;
                }
            }
        }

        // Preload `attn.paged` Tier-1 NVRTC/HIPRTC module once at `load()` when
        // the trace contains any `Attn::Paged` node, so serving never JIT-compiles
        // on the hot path or inside CUDA Graph capture.
        #[cfg(feature = "device")]
        {
            let has_paged_node = trace
                .nodes
                .iter()
                .any(|n| matches!(n.op, poem_ir::Operation::Attn(poem_ir::Attn::Paged { .. })));
            if has_paged_node
                && let Some(spec) = specs.iter().find(|s| {
                    s.symbol == "attn.paged" && matches!(s.impl_, KernelImpl::PoemConfigure(_))
                })
                && let KernelImpl::PoemConfigure(cfg) = &spec.impl_
            {
                #[cfg(not(feature = "rocm"))]
                let (src, entries): (&str, Vec<(String, u32)>) = (
                    "paged.cu",
                    vec![
                        ("pie_paged_step_prepare".into(), 0),
                        ("pie_paged_attn_bf16".into(), 0),
                        ("pie_paged_attn_bf16_warp".into(), 0),
                        ("pie_paged_attn_bf16_gqa_d128_g1".into(), 0),
                        ("pie_paged_attn_bf16_gqa_d128_g2".into(), 0),
                        ("pie_paged_attn_bf16_gqa_d128_g4".into(), 0),
                        ("pie_paged_attn_bf16_gqa_d128_g8".into(), 0),
                        ("pie_paged_attn_bf16_gqa_d64_g1".into(), 0),
                        ("pie_paged_attn_bf16_gqa_d64_g2".into(), 0),
                        ("pie_paged_attn_bf16_gqa_d64_g4".into(), 0),
                        ("pie_paged_attn_bf16_gqa_d64_g8".into(), 0),
                        ("pie_paged_merge_bf16".into(), 0),
                    ],
                );
                #[cfg(feature = "rocm")]
                let (src, entries): (&str, Vec<(String, u32)>) = (
                    "paged_k1.hip",
                    vec![
                        ("pie_paged_step_prepare".into(), 0),
                        ("pie_paged_attn_bf16".into(), 0),
                        ("pie_paged_merge_bf16".into(), 0),
                        ("pie_paged_mfma_decode_prepare".into(), 0),
                        ("pie_paged_mfma_prefill_prepare".into(), 0),
                    ],
                );
                let rel_path = join_kernel_source(&cfg.base_dir, src);
                packs.load_poem_cuda_source(&rel_path, false, &entries)?;
                // Pre-allocate the eager `PieSeqKvMeta` ring and fire-wide
                // per-table slots at `load()` before `SERVING` locks device
                // allocations.
                let meta_bytes = core::mem::size_of::<crate::layout_abi::PieSeqKvMeta>();
                if let Ok(mut ring) = packs.seq_kv_meta_eager.lock() {
                    const RING_SLOTS: usize = 16;
                    while ring.len() < RING_SLOTS {
                        ring.push(SeqKvMetaSlot {
                            host: Pinned::mapped(meta_bytes)?,
                            device: Buffer::zeroed(meta_bytes)?,
                            last_meta: None,
                        });
                    }
                }
                if let Ok(mut map) = packs.seq_kv_meta_fire.lock() {
                    for (idx, row) in trace.caches.iter().enumerate() {
                        if matches!(row, poem_ir::CacheRow::Kv { .. }) {
                            let table = idx as u32;
                            map.entry(table).or_insert(SeqKvMetaSlot {
                                host: Pinned::mapped(meta_bytes)?,
                                device: Buffer::zeroed(meta_bytes)?,
                                last_meta: None,
                            });
                        }
                    }
                }
            }
        }

        Ok(packs)
    }

    /// Registers a statically linked `rlib` kernel plugin (for single-binary /
    /// consolidated `pie-kernels-cuda` builds in N6.2).
    pub fn register_static(
        &mut self,
        entry: pie_kernel_abi::loader::StaticPackEntry,
    ) -> Result<()> {
        self.registry
            .register_static(entry)
            .map_err(|e| Fault::Unsupported(format!("static kernel plugin error: {e}")))
    }

    /// Returns whether any non-builtin Layer-1 or Layer-2 kernel is loaded.
    #[must_use]
    pub fn has_external_kernels(&self) -> bool {
        !self.registry.is_empty()
            || self
                .specs
                .iter()
                .any(|s| !matches!(s.impl_, KernelImpl::Builtin))
    }

    fn prepare_impl_at_load(
        &mut self,
        spec_idx: usize,
        spec: &KernelSpec,
        kimpl: &KernelImpl,
    ) -> Result<()> {
        match kimpl {
            KernelImpl::Builtin | KernelImpl::PoemConfigure(_) | KernelImpl::Launch(_) => Ok(()),
            KernelImpl::ByBucketRows(arms) => {
                for arm in arms {
                    self.prepare_impl_at_load(spec_idx, spec, &arm.impl_)?;
                }
                Ok(())
            }
            KernelImpl::CudaLaunch(g) => {
                self.load_cuda_module(g)?;
                self.ensure_zeroed_slab(
                    spec_idx,
                    g.scratch.zeroed_bytes.max(spec.scratch.zeroed_bytes),
                )?;
                Ok(())
            }
            KernelImpl::SoPlugin {
                library,
                entry,
                scratch,
            } => {
                if self.registry.get(entry).is_none() {
                    self.registry
                        .load_and_register(entry.as_str(), Path::new(library), entry)
                        .map_err(|e| {
                            Fault::Unsupported(format!(
                                "failed to load Layer-2 kernel plugin `{library}` (`{entry}`): {e}"
                            ))
                        })?;
                }
                let zeroed = scratch.zeroed_bytes.max(spec.scratch.zeroed_bytes);
                self.ensure_zeroed_slab(spec_idx, zeroed)?;
                let key = scratch
                    .shared_plan_key
                    .as_deref()
                    .or(spec.scratch.shared_plan_key.as_deref());
                let host_b = scratch
                    .step_plan_host_bytes
                    .max(spec.scratch.step_plan_host_bytes);
                let dev_b = scratch
                    .step_plan_device_bytes
                    .max(spec.scratch.step_plan_device_bytes);
                if let Some(k) = key
                    && (host_b > 0 || dev_b > 0)
                {
                    self.ensure_step_plan_slab(k, entry, host_b as usize, dev_b as usize)?;
                }
                Ok(())
            }
            KernelImpl::RocmLaunch(_)
            | KernelImpl::MetalLaunch(_)
            | KernelImpl::GpuLaunch(_)
            | KernelImpl::MosaicCall(_) => Ok(()),
        }
    }

    fn load_cuda_module(&mut self, g: &GenericLaunchSpec) -> Result<()> {
        #[cfg(all(feature = "cuda", not(feature = "rocm")))]
        {
            use crate::device::dr;
            if self.modules.contains_key(&g.binary) {
                return Ok(());
            }
            if g.binary_bytes.is_empty() {
                return Err(Fault::Unsupported(format!(
                    "Layer-1 CUDA kernel `{}` has empty binary payload",
                    g.binary
                )));
            }
            let mut image = g.binary_bytes.clone();
            if image.last().copied() != Some(0) {
                image.push(0);
            }
            let mut module: dr::CUmodule = core::ptr::null_mut();
            // SAFETY: `image` is valid for the duration of `cuModuleLoadData` and
            // this thread owns the bound CUDA context.
            let code = unsafe { dr::cuModuleLoadData(&raw mut module, image.as_ptr().cast()) };
            if code != dr::CUresult::CUDA_SUCCESS {
                return Err(Fault::Device {
                    call: "cuModuleLoadData",
                    code: code as i32,
                });
            }
            let mut funcs = HashMap::new();
            for pass in &g.passes {
                if funcs.contains_key(&pass.entry) {
                    continue;
                }
                let c_entry = CString::new(pass.entry.as_str()).map_err(|_| {
                    Fault::Unsupported(format!("invalid kernel entry name `{}`", pass.entry))
                })?;
                let mut func: dr::CUfunction = core::ptr::null_mut();
                // SAFETY: `module` is live and `c_entry` is NUL-terminated.
                let fcode =
                    unsafe { dr::cuModuleGetFunction(&raw mut func, module, c_entry.as_ptr()) };
                if fcode != dr::CUresult::CUDA_SUCCESS {
                    // SAFETY: unloading the module we just loaded on failure before returning.
                    unsafe {
                        let _ = dr::cuModuleUnload(module);
                    }
                    return Err(Fault::Device {
                        call: "cuModuleGetFunction",
                        code: fcode as i32,
                    });
                }
                // SAFETY: `func` was just resolved from `module`; eager load avoids
                // lazy-load failures inside CUDA Graph capture.
                let lcode = unsafe { dr::cuFuncLoad(func) };
                if lcode != dr::CUresult::CUDA_SUCCESS {
                    // SAFETY: unloading the module we just loaded on failure before returning.
                    unsafe {
                        let _ = dr::cuModuleUnload(module);
                    }
                    return Err(Fault::Device {
                        call: "cuFuncLoad",
                        code: lcode as i32,
                    });
                }
                if let Err(fault) = crate::program::compile::function_spill(&pass.entry, func) {
                    // SAFETY: unloading the module we just loaded on failure before returning.
                    unsafe {
                        let _ = dr::cuModuleUnload(module);
                    }
                    return Err(fault);
                }
                let smem = pass.max_dynamic_smem.max(pass.shared_mem_bytes);
                if smem > 48 * 1024 {
                    // SAFETY: `func` is a live CUfunction handle.
                    let acode = unsafe {
                        dr::cuFuncSetAttribute(
                            func,
                            dr::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                            smem as i32,
                        )
                    };
                    if acode != dr::CUresult::CUDA_SUCCESS {
                        // SAFETY: unloading the module we just loaded on failure before returning.
                        unsafe {
                            let _ = dr::cuModuleUnload(module);
                        }
                        return Err(Fault::Device {
                            call: "cuFuncSetAttribute",
                            code: acode as i32,
                        });
                    }
                }
                funcs.insert(
                    pass.entry.clone(),
                    LoadedFunc::new(func, if smem > 48 * 1024 { smem } else { 0 }, false),
                );
            }
            self.modules
                .insert(g.binary.clone(), LoadedModule { module, funcs });
            Ok(())
        }
        #[cfg(not(all(feature = "cuda", not(feature = "rocm"))))]
        {
            let _ = g;
            Ok(())
        }
    }

    fn ensure_zeroed_slab(&mut self, spec_idx: usize, bytes: u64) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        let need = bytes as usize;
        if let Some(existing) = self.zeroed_slabs.get(&spec_idx)
            && existing.bytes() >= need
        {
            return Ok(());
        }
        let buf = Buffer::zeroed(need)?;
        self.zeroed_slabs.insert(spec_idx, buf);
        Ok(())
    }

    fn ensure_step_plan_slab(
        &mut self,
        key: &str,
        plugin_key: &str,
        host_bytes: usize,
        device_bytes: usize,
    ) -> Result<()> {
        if let Some(existing) = self.step_plans.get(key)
            && existing.host_bytes >= host_bytes
            && existing.device_bytes >= device_bytes
        {
            return Ok(());
        }
        let host = if host_bytes > 0 {
            Some(Pinned::mapped(host_bytes)?)
        } else {
            None
        };
        let device = if device_bytes > 0 {
            Some(Buffer::zeroed(device_bytes)?)
        } else {
            None
        };
        self.step_plans.insert(
            key.to_owned(),
            StepPlanSlab {
                plugin_key: plugin_key.to_owned(),
                host,
                device,
                host_bytes,
                device_bytes,
            },
        );
        Ok(())
    }

    fn plan_cover_so_plugins(
        &mut self,
        device: &Context,
        cover_id: u32,
        cand: &Realization,
        spec: &KernelSpec,
        call: &BoundCall,
        kimpl: &KernelImpl,
    ) -> Result<()> {
        match kimpl {
            KernelImpl::ByBucketRows(arms) => {
                for arm in arms {
                    self.plan_cover_so_plugins(device, cover_id, cand, spec, call, &arm.impl_)?;
                }
                Ok(())
            }
            KernelImpl::SoPlugin { entry, scratch, .. } => {
                let mut res = PiePlanResult::default();
                let mut destroy_fn = None;
                let mut ran_plan = false;
                if !self.plan_states.contains_key(&cover_id)
                    && let Some(plugin) = self.registry.get(entry)
                {
                    let c_sym = CString::new(call.symbol.as_str()).unwrap_or_default();
                    let attrs = encode_attrs(&call.attrs);
                    let comm = PieCommView {
                        nccl_comm: device
                            .ctx()
                            .comm("plugin.plan")
                            .unwrap_or(core::ptr::null_mut()),
                        ..PieCommView::default()
                    };
                    let handles = self.build_handles(
                        device.stream(),
                        blas_handle(device.ctx(), "plugin.plan"),
                        &raw const comm,
                    );
                    let req = PiePlanRequest {
                        symbol: c_sym.as_ptr(),
                        alt: call.alt,
                        _pad: [0; 3],
                        n_ins: call.ins.len() as u32,
                        ins: core::ptr::null(),
                        n_outs: call.outs.len() as u32,
                        outs: core::ptr::null(),
                        n_attrs: attrs.len() as u32,
                        attrs: attrs.as_ptr(),
                        max_bucket_rows: 1,
                        handles: &raw const handles,
                    };
                    // SAFETY: `req` points to valid locals for the duration of `plan()`.
                    match unsafe { plugin.plan(&req) } {
                        Ok(planned) => {
                            res = planned;
                        }
                        Err(PieStatus::Declined) => {}
                        Err(status) => {
                            return Err(Fault::Unsupported(format!(
                                "Layer-2 plugin `{entry}` plan() failed with {status:?}"
                            )));
                        }
                    }
                    destroy_fn = plugin.vtable().destroy;
                    ran_plan = true;
                }
                if ran_plan {
                    if !res.user_handle.is_null() {
                        self.plan_states.insert(
                            cover_id,
                            PlanState {
                                ptr: res.user_handle,
                                destroy: destroy_fn,
                            },
                        );
                    }
                    if res.zeroed_scratch_bytes > 0 {
                        let bid = match cand.binding {
                            Binding::Pack(b) => b.0 as usize,
                            _ => 0,
                        };
                        self.ensure_zeroed_slab(bid, res.zeroed_scratch_bytes)?;
                    }
                    if res.step_plan_host_bytes > 0 || res.step_plan_device_bytes > 0 {
                        let key = scratch
                            .shared_plan_key
                            .as_deref()
                            .or(spec.scratch.shared_plan_key.as_deref())
                            .unwrap_or(entry.as_str());
                        self.ensure_step_plan_slab(
                            key,
                            entry,
                            res.step_plan_host_bytes as usize,
                            res.step_plan_device_bytes as usize,
                        )?;
                    }
                }
                // Capture-Policing Gate: for `CaptureSafe` plugins, run a dry
                // warmup probe under `cudaStreamCaptureModeThreadLocal` so any
                // plugin calling `cudaMalloc` or illegal host sync inside
                // `enqueue()` is rejected immediately at `load()`.
                if cand.mode == ExecCapability::CaptureSafe
                    && let Some(plugin) = self.registry.get(entry)
                {
                    let user_handle = self
                        .plan_states
                        .get(&cover_id)
                        .map_or(core::ptr::null_mut(), |p| p.ptr);
                    verify_plugin_capture_safety(device, &self.device, plugin, user_handle, call)?;
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    fn build_handles(
        &self,
        stream: *mut c_void,
        cublaslt_handle: *mut c_void,
        comm_view: *const PieCommView,
    ) -> PieBackendHandles {
        PieBackendHandles {
            backend_kind: PieBackendKind::Cuda as u32,
            device_ordinal: self.device.ordinal,
            sm_arch: self.device.sm_arch,
            num_sms: self.device.sm_count,
            stream,
            cublaslt_handle,
            device_props: core::ptr::null(),
            comm_view,
        }
    }

    /// Invokes `prepare()` once per unique `shared_plan_key` at step-begin and
    /// copies any host plan slab asynchronously to device memory on `stream`.
    pub fn prepare_step(&self, live_rows: u32, lanes: u32, stream: *mut c_void) -> Result<()> {
        #[cfg(feature = "device")]
        if let Ok(mut keys) = self.prepared_step_keys.lock() {
            keys.clear();
        }
        #[cfg(feature = "device")]
        if let Ok(mut st) = self.step_plan_pool_state.lock() {
            st.written.clear();
        }
        for slab in self.step_plans.values() {
            let Some(plugin) = self.registry.get(&slab.plugin_key) else {
                continue;
            };
            let host_ptr = slab
                .host
                .as_ref()
                .map_or(core::ptr::null_mut(), |h| h.host().cast());
            let comm = PieCommView::default();
            let handles = self.build_handles(stream, core::ptr::null_mut(), &raw const comm);
            let ctx = PiePrepareCtx {
                user_handle: core::ptr::null_mut(),
                live_rows,
                row_offset: 0,
                lanes,
                lane_offset: 0,
                pinned_staging: host_ptr,
                pinned_bytes: slab.host_bytes as u64,
                handles: &raw const handles,
            };
            // SAFETY: `ctx` points to live pinned staging and handles for the call.
            let status = unsafe { plugin.prepare(&ctx) };
            if status != PieStatus::Ok {
                return Err(Fault::Unsupported(format!(
                    "Layer-2 plugin `{}` prepare() failed with {status:?}",
                    slab.plugin_key
                )));
            }
            #[cfg(feature = "device")]
            if let (Some(h), Some(d)) = (slab.host.as_ref(), slab.device.as_ref()) {
                let n = slab.host_bytes.min(slab.device_bytes);
                if n > 0 {
                    // SAFETY: `h` is pinned host memory, `d` is device memory,
                    // `stream` is live; both slabs live for the entire `Shell`.
                    unsafe {
                        crate::device::ctx::check(
                            "cudaMemcpyAsync(step_plan)",
                            crate::device::rt::cudaMemcpyAsync(
                                d.ptr() as *mut c_void,
                                h.host().cast(),
                                n,
                                crate::device::rt::cudaMemcpyKind::cudaMemcpyHostToDevice,
                                stream.cast(),
                            ),
                        )?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Runs per-step plugin preparation and stages fire-wide `PieSeqKvMeta`
    /// descriptors (stream-ordered H2D outside graph capture) so both eager
    /// and CUDA Graph-replayed `attn.paged` / `attn.mla` launches read fresh
    /// KV metadata at constant device addresses.
    pub fn prepare_step_with_run(
        &self,
        run: &Run<'_>,
        live_rows: u32,
        lanes: u32,
        stream: *mut c_void,
    ) -> Result<()> {
        self.prepare_step(live_rows, lanes, stream)?;
        #[cfg(feature = "device")]
        {
            if crate::sizing::active() {
                return Ok(());
            }
            let qo_ptr = run
                .qo_indptr_absolute()
                .unwrap_or_else(|| run.qo_indptr())
                .ptr;
            let mask_indptr_ptr = run.mask_indptr().map_or(0, |t| t.ptr);
            let mask_origin_ptr = run.mask_origin().map_or(0, |t| t.ptr);
            let mask_bits_ptr = run.maybe_mask_bits().map_or(0, |t| t.ptr);
            let num_seqs = run.fire_lanes();
            let mut seen = std::collections::HashSet::new();
            let mut map = self
                .seq_kv_meta_fire
                .lock()
                .map_err(|_| Fault::Unsupported("seq_kv_meta_fire mutex poisoned".into()))?;
            for entry in &run.caches().0 {
                let crate::run::CachePool::Kv { table, pool } = entry else {
                    continue;
                };
                if !seen.insert(*table) {
                    continue;
                }
                let meta = crate::layout_abi::PieSeqKvMeta {
                    qo_indptr: qo_ptr,
                    kv_page_indices: pool.page_indices.ptr,
                    kv_page_indptr: pool.page_indptr.ptr,
                    kv_last_page_lens: pool.last_page_lens.ptr,
                    kv_len: run.fire_kv_len_ptr(*table),
                    mask_indptr: mask_indptr_ptr,
                    mask_origin: mask_origin_ptr,
                    mask_bits: mask_bits_ptr,
                    num_seqs,
                    page_size: pool.page_size.max(1) as u32,
                    max_pages_per_seq: pool.max_pages_per_request.max(0) as u32,
                    flags: (pool.layout as u32) & 1,
                };
                let slot = match map.entry(*table) {
                    std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                    std::collections::hash_map::Entry::Vacant(e) => {
                        if crate::device::alloc::is_serving() {
                            continue;
                        }
                        let bytes = core::mem::size_of::<crate::layout_abi::PieSeqKvMeta>();
                        e.insert(SeqKvMetaSlot {
                            host: Pinned::mapped(bytes)?,
                            device: Buffer::zeroed(bytes)?,
                            last_meta: None,
                        })
                    }
                };
                if slot.last_meta.as_ref() != Some(&meta) {
                    upload_seq_kv_meta(slot, &meta, stream)?;
                    slot.last_meta = Some(meta);
                }
            }
        }
        #[cfg(not(feature = "device"))]
        {
            let _ = run;
        }
        Ok(())
    }
    /// Returns whether a non-`fused.*` primitive `.poem` spec is loaded for `symbol`.
    #[must_use]
    pub fn has_primitive(&self, symbol: &str) -> bool {
        self.primitive_specs.contains_key(symbol)
    }

    #[must_use]
    pub fn has_attn_paged(&self) -> bool {
        self.primitive_specs.contains_key("attn.paged")
    }

    /// Number of `attn.paged` dispatches executed via Tier-1 `.poem` `PoemConfigure`.
    #[must_use]
    pub fn attn_paged_dispatches(&self) -> u64 {
        self.attn_paged_dispatches
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    #[cfg(feature = "device")]
    #[allow(clippy::too_many_arguments)]
    fn resolve_seq_kv_meta_ptr(
        &self,
        run: &Run<'_>,
        table: u32,
        pool: &crate::kernels_cuda::KvPool,
        stage_ptr: u64,
        span_lanes: u32,
        mask_bits_ptr: u64,
        stream: *mut c_void,
        capturing: bool,
        serving: bool,
        op: &'static str,
    ) -> std::result::Result<Option<u64>, KernelError> {
        if crate::sizing::active() {
            let bytes = core::mem::size_of::<crate::layout_abi::PieSeqKvMeta>();
            if let Ok(mut map) = self.seq_kv_meta_fire.lock()
                && !map.contains_key(&table)
                && let (Ok(host), Ok(device)) = (Pinned::mapped(bytes), Buffer::zeroed(bytes))
            {
                map.insert(
                    table,
                    SeqKvMetaSlot {
                        host,
                        device,
                        last_meta: None,
                    },
                );
            }
            if let Ok(mut ring) = self.seq_kv_meta_eager.lock() {
                const RING_SLOTS: usize = 16;
                while ring.len() < RING_SLOTS {
                    let (Ok(host), Ok(device)) = (Pinned::mapped(bytes), Buffer::zeroed(bytes))
                    else {
                        break;
                    };
                    ring.push(SeqKvMetaSlot {
                        host,
                        device,
                        last_meta: None,
                    });
                }
            }
            return Ok(Some(0));
        }
        // Resolve `SEQ_KV_META` device pointer:
        // - Armed fire-base graph (`stage_ptr != 0`, i.e. `whole || plane`):
        //   use fire-wide slot updated by `prepare_step_with_run` (constant
        //   pointer, zero H2D in capture; `step_prepare` slices the window
        //   via `stage_ptr`).
        // - Non-armed captured window (`stage_ptr == 0 && capturing`, e.g.
        //   a gathered/fragmented window whose `q`/`out`/`qo_indptr`/`pool`
        //   are window-local): never bake fire-wide `seq_kv_meta_fire` into
        //   a window-local body — decline to the window-scoped plan path.
        // - Eager (`stage_ptr == 0 && !capturing`): upload current window's
        //   `PieSeqKvMeta` into the stream-ordered eager ring.
        if stage_ptr == 0 && capturing {
            return Ok(None);
        }
        let ptr = if stage_ptr != 0 {
            self.seq_kv_meta_fire
                .lock()
                .ok()
                .and_then(|m| m.get(&table).map(|s| s.device.ptr()))
                .unwrap_or(0)
        } else {
            let kv_meta = crate::layout_abi::PieSeqKvMeta {
                qo_indptr: run.qo_indptr().ptr,
                kv_page_indices: pool.page_indices.ptr,
                kv_page_indptr: pool.page_indptr.ptr,
                kv_last_page_lens: pool.last_page_lens.ptr,
                kv_len: run.fire_kv_len_ptr(table),
                mask_indptr: run.mask_indptr().map_or(0, |t| t.ptr),
                mask_origin: run.mask_origin().map_or(0, |t| t.ptr),
                mask_bits: mask_bits_ptr,
                num_seqs: span_lanes,
                page_size: pool.page_size.max(1) as u32,
                max_pages_per_seq: pool.max_pages_per_request.max(0) as u32,
                flags: (pool.layout as u32) & 1,
            };
            let mut ring = self
                .seq_kv_meta_eager
                .lock()
                .map_err(|_| KernelError::Backend {
                    op,
                    detail: "seq_kv_meta_eager mutex poisoned".into(),
                })?;
            const RING_SLOTS: usize = 16;
            if ring.len() < RING_SLOTS {
                if serving {
                    return Ok(None);
                }
                let bytes = core::mem::size_of::<crate::layout_abi::PieSeqKvMeta>();
                while ring.len() < RING_SLOTS {
                    ring.push(SeqKvMetaSlot {
                        host: Pinned::mapped(bytes).map_err(|e| KernelError::Backend {
                            op,
                            detail: format!("alloc pinned seq_kv_meta: {e}"),
                        })?,
                        device: Buffer::zeroed(bytes).map_err(|e| KernelError::Backend {
                            op,
                            detail: format!("alloc device seq_kv_meta: {e}"),
                        })?,
                        last_meta: None,
                    });
                }
            }
            let idx = self
                .seq_kv_meta_cursor
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                % RING_SLOTS;
            upload_seq_kv_meta(&mut ring[idx], &kv_meta, stream).map_err(|e| {
                KernelError::Backend {
                    op,
                    detail: format!("upload seq_kv_meta: {e}"),
                }
            })?;
            ring[idx].device.ptr()
        };
        if ptr == 0 {
            return Ok(None);
        }
        Ok(Some(ptr))
    }

    /// Dispatches a direct primitive op (non-`fused.*`, e.g. `attn.paged`,
    /// `elemwise.*`, `linear.*`, `ssm.*`) through its registered Tier-1 `.poem`
    /// `PoemConfigure` spec.
    ///
    /// Returns `Ok(true)` if executed (or pre-sized under `sizing::active()`),
    /// and `Ok(false)` if no spec is registered or the spec declined so the
    /// caller falls back cleanly.
    pub(crate) fn try_dispatch_primitive(
        &self,
        run: &mut Run<'_>,
        call: &BoundCall,
        meta: PrimitiveMeta,
    ) -> std::result::Result<bool, KernelError> {
        if run.resolving_builtins_on() {
            return Ok(false);
        }
        #[cfg(feature = "device")]
        {
            let Some(&spec_idx) = self.primitive_specs.get(call.symbol.as_str()) else {
                return Ok(false);
            };
            let Some(spec) = self.specs.get(spec_idx) else {
                return Ok(false);
            };
            let KernelImpl::PoemConfigure(cfg) = &spec.impl_ else {
                return Ok(false);
            };

            let kv_info = match meta.kv_cache {
                Some(cache) => match resolve_kv_pool(run, cache, meta.kv_pool_mode) {
                    Some(pair) => Some(pair),
                    None => return Ok(false),
                },
                None => None,
            };

            let lane_shaped = call
                .outs
                .iter()
                .flatten()
                .any(|&v| run.unwindowed_shaped(v));
            let expert_shaped = call.outs.iter().flatten().any(|&v| run.expert_shaped(v));
            let voxel_shaped = call.outs.iter().flatten().any(|&v| run.voxel_shaped(v));
            let unwindowed = meta.unwindowed || lane_shaped || expert_shaped || voxel_shaped;
            let first_out_id = call.outs.iter().flatten().next().copied();
            let fan = first_out_id.map_or(1, |v| run.plane_fan(v).max(1));
            let first_out_rows = first_out_id
                .filter(|&v| run.resolvable(v))
                .map(|v| run.tensor(v).rows);

            let stage_ptr = if unwindowed {
                0
            } else if meta.kv_cache.is_some() {
                if run.is_absolute_base() {
                    match run.ctx().stage() {
                        crate::kernels_cuda::ArgValue::Ptr(p) => p,
                        _ => 0,
                    }
                } else {
                    0
                }
            } else {
                match run.ctx().stage() {
                    crate::kernels_cuda::ArgValue::Ptr(p) => p,
                    _ => 0,
                }
            };

            let span = run.window().span();
            let live_rows = if meta.live_rows > 0 {
                meta.live_rows
            } else if unwindowed {
                (first_out_rows.unwrap_or(1).max(1) / fan).max(1)
            } else if span.rows > 0 {
                span.rows
            } else {
                first_out_rows.unwrap_or(1).max(1)
            };
            // Unstaged and eager, nothing stops the grid at the window's rows.
            let eager_unstaged =
                stage_ptr == 0 && !crate::device::alloc::is_capturing(run.ctx().stream());
            let bucket_rows = if meta.kv_cache.is_some() && eager_unstaged {
                live_rows
            } else if meta.kv_cache.is_some() {
                run.window_bucket_rows(live_rows)
            } else if unwindowed {
                live_rows
            } else if stage_ptr != 0 {
                let raw = first_out_rows.unwrap_or(run.ctx().pad().bucket);
                (raw / fan).max(live_rows)
            } else {
                run.ctx().pad().bucket.max(live_rows)
            };

            let plan_key = PrimitivePlanKey {
                spec_idx,
                bucket_rows,
                fan,
                shape_hash: hash_primitive_call(run, call, meta.kv_cache, meta.kv_slab),
                extra_key: meta.extra_key,
            };
            let cached = self
                .primitive_plans
                .read()
                .ok()
                .and_then(|g| g.get(&plan_key).cloned());
            let plan_opt = match cached {
                Some(p) => p,
                None => {
                    let slots = self.slots.get(&call.symbol);
                    let mut call_snap =
                        build_call_snapshot_from_run(run, call, slots, bucket_rows, fan);
                    if let Some((_, _, _, stride)) = meta.kv_slab {
                        call_snap.attrs.insert(
                            "kv_slab_stride".into(),
                            BoundAttr::I32(i32::try_from(stride).unwrap_or(0)),
                        );
                    }
                    let dev_snap = dev_snapshot(&self.device);
                    let computed = match poem::star::pattern::eval_configure_variants(
                        cfg, &call_snap, &dev_snap,
                    ) {
                        Ok(plan) => plan,
                        Err(e) => {
                            tracing::warn!("{} configure() declined cleanly: {e}", call.symbol);
                            None
                        }
                    };
                    if let Ok(mut g) = self.primitive_plans.write() {
                        g.insert(plan_key, computed.clone());
                    }
                    computed
                }
            };
            let Some(plan) = plan_opt else {
                return Ok(false);
            };

            #[cfg(feature = "rocm")]
            if plan_requires_cuda_only(&plan) {
                return Ok(false);
            }

            let stream = run.ctx().stream();
            let capturing = crate::device::alloc::is_capturing(stream);
            let serving = crate::device::alloc::is_serving();

            let Some(PlanResources {
                step_plan: step_plan_override,
                scratch_ptr: scratch_override_ptr,
                zeroed_ptr: zeroed_override_ptr,
            }) = self.ensure_plan_resources(
                run.ctx(),
                spec_idx,
                &spec.symbol,
                &cfg.base_dir,
                &plan,
                "primitive",
                stream,
                capturing,
                serving,
            )?
            else {
                return Ok(false);
            };

            let plan_uses_seq_kv_meta = plan.step_prepare.as_ref().is_some_and(|sp| {
                sp.pass
                    .args
                    .iter()
                    .any(|a| matches!(a, LaunchArg::SeqKvMeta))
            }) || plan.passes.iter().any(|op| match op {
                PassOp::Launch(p) => p.args.iter().any(|a| matches!(a, LaunchArg::SeqKvMeta)),
                PassOp::BlasGemm(_) | PassOp::MemsetZero(_) => false,
            });
            let seq_kv_meta_ptr = if plan_uses_seq_kv_meta && let Some((table, pool)) = kv_info {
                let Some(ptr) = self.resolve_seq_kv_meta_ptr(
                    run,
                    table,
                    &pool,
                    stage_ptr,
                    span.lanes,
                    meta.mask_bits_ptr,
                    stream,
                    capturing,
                    serving,
                    "primitive",
                )?
                else {
                    return Ok(false);
                };
                if crate::sizing::active() {
                    return Ok(true);
                }
                ptr
            } else {
                // A size-only walk stops here, but for a plan holding a product
                // (`blas_gemm`): its own path sizes the slabs it takes (the
                // workspace, the batch engine's partials) in the plan's pass,
                // and the plan's launches run nothing under the walk.
                let sizes_a_product = plan
                    .passes
                    .iter()
                    .any(|op| matches!(op, PassOp::BlasGemm(_)));
                if crate::sizing::active() && !sizes_a_product {
                    return Ok(true);
                }
                0
            };

            self.dispatch_concrete_plan_with_meta(
                run,
                CoverId(u32::MAX),
                spec_idx,
                spec,
                call,
                &cfg.base_dir,
                &plan,
                unwindowed,
                stage_ptr,
                live_rows,
                bucket_rows,
                seq_kv_meta_ptr,
                step_plan_override,
                scratch_override_ptr,
                zeroed_override_ptr,
                meta,
            )
        }
        #[cfg(not(feature = "device"))]
        {
            let _ = (run, call, meta);
            Ok(false)
        }
    }

    /// Dispatches a primitive `Attn::Paged` op through the Tier-1 `attn.paged`
    /// `.poem` `configure(call, dev)` launcher (`paged.cu` / `paged.hip`).
    ///
    /// Returns `Ok(true)` if executed (or pre-sized under `sizing::active()`),
    /// and `Ok(false)` if the spec declined so `dispatch/attn.rs` falls back.
    pub(crate) fn try_dispatch_attn_paged(
        &self,
        run: &mut Run<'_>,
        call: &BoundCall,
        cache: poem_ir::ValueId,
        live_rows: u32,
        mask_bits_ptr: u64,
    ) -> std::result::Result<bool, KernelError> {
        let ran = self.try_dispatch_primitive(
            run,
            call,
            PrimitiveMeta {
                kv_cache: Some(cache),
                live_rows,
                mask_bits_ptr,
                ..Default::default()
            },
        )?;
        if ran && !crate::sizing::active() {
            self.attn_paged_dispatches
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        Ok(ran)
    }

    /// Returns the number of loaded Tier-1 `.poem` kernel specs and Tier-2 `.so`
    /// `PieKernelVtable` plugins.
    #[must_use]
    pub fn plugin_count(&self) -> usize {
        self.registry.len()
            + self
                .specs
                .iter()
                .filter(|s| !matches!(s.impl_, KernelImpl::Builtin))
                .count()
    }

    /// Dispatches a `Binding::Pack(bid)` realization if its [`KernelSpec::impl_`]
    /// is a non-builtin Layer-1 launch, a Layer-2 `.so` plugin, or a consolidated
    /// static `pie-kernels-*` [`PieKernelVtable`] entry.
    ///
    /// Returns `Ok(None)` when no plugin handles it (so the caller proceeds to
    /// built-in dispatch), `Ok(Some(true))` when executed, and `Ok(Some(false))`
    /// when a non-builtin realization did not match or declined.
    pub fn try_dispatch(
        &self,
        run: &mut Run<'_>,
        cover_id: CoverId,
        cand: &Realization,
        rows: u32,
    ) -> std::result::Result<Option<bool>, KernelError> {
        let Binding::Pack(bid) = cand.binding else {
            return Ok(None);
        };
        let Some(spec) = self.specs.get(bid.0 as usize) else {
            return Ok(None);
        };
        if !cand.guard.matches_rows(rows) {
            return Ok(Some(false));
        }
        let kimpl = select_arm(&spec.impl_, rows);
        let Some(call) = cand.call.as_ref() else {
            return Ok(None);
        };
        match kimpl {
            KernelImpl::Builtin => {
                // Route symbols shipped in the consolidated `pie-kernels-cuda`
                // pack through `PieKernelVtable` + borrowed `PieBackendHandles`!
                // If the pack declines (e.g. out-of-place alias or lane-shaped
                // readout), return `Ok(None)` so `backend-cuda` falls back cleanly.
                if self.registry.get(call.symbol.as_str()).is_some()
                    && !call
                        .outs
                        .iter()
                        .flatten()
                        .any(|&v| run.unwindowed_shaped(v))
                {
                    let scratch = poem_ir::ScratchSpec::default();
                    if self.dispatch_so_plugin(
                        run,
                        cover_id,
                        bid.0 as usize,
                        spec,
                        call,
                        call.symbol.as_str(),
                        &scratch,
                        rows,
                    )? {
                        return Ok(Some(true));
                    }
                }
                Ok(None)
            }
            KernelImpl::PoemConfigure(cfg) => self
                .dispatch_poem_configure(run, cover_id, bid.0 as usize, spec, call, cfg, rows)
                .map(Some),
            KernelImpl::Launch(plan) => {
                let lane_shaped = call
                    .outs
                    .iter()
                    .flatten()
                    .any(|&v| run.unwindowed_shaped(v));
                let first_out_rows = call
                    .outs
                    .iter()
                    .flatten()
                    .next()
                    .map(|&v| run.tensor(v).rows);
                let stage_ptr = if lane_shaped {
                    0
                } else {
                    match run.ctx().stage() {
                        crate::kernels_cuda::ArgValue::Ptr(p) => p,
                        _ => 0,
                    }
                };
                let span = run.window().span();
                let live_rows = if lane_shaped {
                    first_out_rows.unwrap_or(rows).max(1)
                } else if span.rows > 0 {
                    span.rows
                } else {
                    rows.max(1)
                };
                let bucket_rows = if lane_shaped {
                    live_rows
                } else if stage_ptr != 0 {
                    first_out_rows
                        .unwrap_or(run.ctx().pad().bucket)
                        .max(live_rows)
                } else {
                    run.ctx().pad().bucket.max(live_rows)
                };
                self.dispatch_concrete_plan(
                    run,
                    cover_id,
                    bid.0 as usize,
                    spec,
                    call,
                    "",
                    plan,
                    lane_shaped,
                    stage_ptr,
                    live_rows,
                    bucket_rows,
                )
                .map(Some)
            }
            KernelImpl::CudaLaunch(g) => self
                .dispatch_cuda_launch(run, cover_id, bid.0 as usize, spec, call, g, rows)
                .map(Some),
            KernelImpl::SoPlugin { entry, scratch, .. } => self
                .dispatch_so_plugin(
                    run,
                    cover_id,
                    bid.0 as usize,
                    spec,
                    call,
                    entry,
                    scratch,
                    rows,
                )
                .map(Some),
            _ => Ok(Some(false)),
        }
    }

    /// The entries the load below asks each `.poem` source unit for: every
    /// cover's configure probes (the rungs [`Self::preload_poem_configure_cover`]
    /// walks), by module key, each with the most dynamic shared memory asked.
    #[cfg(feature = "device")]
    fn poem_unit_entries(
        &self,
        trace: &Trace,
        specs: &[KernelSpec],
    ) -> HashMap<String, HashMap<String, u32>> {
        let dev_snap = dev_snapshot(&self.device);
        let mut units: HashMap<String, HashMap<String, u32>> = HashMap::new();
        for cover in &trace.covers {
            for cand in &cover.candidates {
                let (Binding::Pack(bid), Some(call)) = (cand.binding, cand.call.as_ref()) else {
                    continue;
                };
                let Some(KernelImpl::PoemConfigure(cfg)) =
                    specs.get(bid.0 as usize).map(|s| &s.impl_)
                else {
                    continue;
                };
                let slots = self.slots.get(&call.symbol).cloned();
                for &probe_rows in &[1u32, 16, 64, 256, 1024] {
                    let mut call_snap =
                        build_call_snapshot_from_trace(trace, call, slots.as_ref(), probe_rows);
                    populate_tuning_snapshot(&self.tuning, &mut call_snap.tuning);
                    let Ok(Some(plan)) =
                        poem::star::pattern::eval_configure_variants(cfg, &call_snap, &dev_snap)
                    else {
                        continue;
                    };
                    let prep = plan.step_prepare.as_ref().map(|p| &p.pass);
                    let launches = plan.passes.iter().filter_map(|op| match op {
                        PassOp::Launch(pass) if pass.native.is_none() => Some(pass),
                        _ => None,
                    });
                    for pass in prep.into_iter().chain(launches) {
                        let slot = units
                            .entry(poem_module_key(
                                &join_kernel_source(&cfg.base_dir, &pass.source),
                                pass.arch_accelerated,
                            ))
                            .or_default()
                            .entry(pass.entry.clone())
                            .or_insert(0);
                        *slot = (*slot).max(pass.max_dynamic_smem.max(pass.shared_mem_bytes));
                    }
                }
            }
        }
        units
    }

    #[cfg(feature = "device")]
    fn preload_poem_configure_cover(
        &mut self,
        trace: &Trace,
        spec_idx: usize,
        call: &BoundCall,
        cfg: &PoemConfigureSpec,
    ) -> Result<()> {
        let slots = self.slots.get(&call.symbol).cloned();
        let dev_snap = dev_snapshot(&self.device);
        // Probe representative bucket rungs at load() so every template
        // instantiation, CUDA source module, zeroed slab, and step_prepare slab
        // is JIT-compiled and allocated once up-front before CUDA Graph capture.
        let mut by_unit: HashMap<(String, bool), Vec<(String, u32)>> = HashMap::new();
        let mut max_zeroed = 0u64;
        let mut step_preps: HashMap<String, u64> = HashMap::new();

        for &probe_rows in &[1u32, 16, 64, 256, 1024] {
            let mut call_snap =
                build_call_snapshot_from_trace(trace, call, slots.as_ref(), probe_rows);
            populate_tuning_snapshot(&self.tuning, &mut call_snap.tuning);
            let plan = poem::star::pattern::eval_configure_variants(cfg, &call_snap, &dev_snap)
                .map_err(|e| {
                    Fault::Unsupported(format!("configure() failed for `{}`: {e}", call.symbol))
                })?;
            let Some(plan) = plan else {
                continue;
            };
            max_zeroed = max_zeroed.max(plan.zeroed_bytes);
            if let Some(prep) = &plan.step_prepare {
                let rel = join_kernel_source(&cfg.base_dir, &prep.pass.source);
                let smem = prep.pass.max_dynamic_smem.max(prep.pass.shared_mem_bytes);
                by_unit
                    .entry((rel, prep.pass.arch_accelerated))
                    .or_default()
                    .push((prep.pass.entry.clone(), smem));
                let cur = step_preps.entry(prep.key.clone()).or_insert(0);
                *cur = (*cur).max(prep.plan_bytes);
            }
            for op in &plan.passes {
                if let PassOp::Launch(pass) = op
                    && pass.native.is_none()
                {
                    let rel = join_kernel_source(&cfg.base_dir, &pass.source);
                    let smem = pass.max_dynamic_smem.max(pass.shared_mem_bytes);
                    by_unit
                        .entry((rel, pass.arch_accelerated))
                        .or_default()
                        .push((pass.entry.clone(), smem));
                }
            }
        }

        if max_zeroed > 0 {
            self.ensure_zeroed_slab(spec_idx, max_zeroed)?;
        }
        for (key, dev_bytes) in step_preps {
            if dev_bytes > 0 {
                self.ensure_step_plan_slab(&key, "", 0, dev_bytes as usize)?;
            }
        }
        for ((rel_path, arch_accelerated), entries) in by_unit {
            if let Err(err) = self.load_poem_cuda_source(&rel_path, arch_accelerated, &entries) {
                let err_text = err.to_string();
                let is_rocm_scratch = cfg!(feature = "rocm")
                    && (err_text.contains("scratch") || err_text.contains("asks the HIP runtime"));
                if !is_rocm_scratch {
                    return Err(err);
                }
                let mod_key = poem_module_key(&rel_path, arch_accelerated);
                // Retry each entry individually so non-spilling entries in the same
                // source unit still load, and record only spilling entries as declined
                // so the laminar cover tree falls back cleanly instead of failing load.
                let mut seen = std::collections::HashSet::new();
                for (entry, smem) in entries {
                    if !seen.insert(entry.clone()) {
                        continue;
                    }
                    if let Err(one_err) =
                        self.compile_dynamic_entry(&rel_path, arch_accelerated, &entry, smem, false)
                    {
                        let one_text = one_err.to_string();
                        let one_scratch = one_text.contains("scratch")
                            || one_text.contains("asks the HIP runtime");
                        if one_scratch {
                            tracing::warn!(
                                "declining Tier-1 entry `{entry}` in `{rel_path}` at load due to HIP scratch: {one_text}"
                            );
                            if let Ok(mut failed) = self.failed_dynamic_entries.lock() {
                                failed.insert((mod_key.clone(), entry));
                            }
                        } else {
                            return Err(one_err);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[cfg(feature = "device")]
    fn load_poem_cuda_source(
        &mut self,
        rel_path: &str,
        arch_accelerated: bool,
        entries: &[(String, u32)],
    ) -> Result<()> {
        use crate::device::dr;
        let mod_key = poem_module_key(rel_path, arch_accelerated);

        // Merge with any previously requested entries for this source unit so
        // every template instantiation lives in the same loaded CUmodule.
        let mut merged: HashMap<String, u32> = HashMap::new();
        if let Some(existing) = self.modules.get(&mod_key) {
            if entries.iter().all(|(e, _)| existing.funcs.contains_key(e)) {
                #[cfg(not(feature = "rocm"))]
                for (e, smem) in entries {
                    if *smem > 48 * 1024
                        && let Some(lf) = existing.funcs.get(e)
                    {
                        lf.ensure_smem(e, *smem, false).map_err(|err| {
                            Fault::Unsupported(format!(
                                "failed to raise dynamic smem for `{e}`: {err}"
                            ))
                        })?;
                    }
                }
                return Ok(());
            }
            for (k, lf) in &existing.funcs {
                #[cfg(not(feature = "rocm"))]
                let prev = lf.configured_smem();
                #[cfg(feature = "rocm")]
                let prev = {
                    let _ = lf;
                    0u32
                };
                merged.insert(k.clone(), prev);
            }
        }
        for (e, smem) in entries {
            let slot = merged.entry(e.clone()).or_insert(0);
            *slot = (*slot).max(*smem);
        }
        // The unit compiles with every entry the load will ask it for, so a
        // later cover's entry finds it loaded instead of recompiling the unit.
        if let Some(all) = self.unit_entries.get(&mod_key) {
            for (e, smem) in all {
                let slot = merged.entry(e.clone()).or_insert(0);
                *slot = (*slot).max(*smem);
            }
        }
        let mut entry_names: Vec<String> = merged.keys().cloned().collect();
        entry_names.sort();
        let source_text = resolve_cuda_source_text(rel_path, self.allow_overlays)?;
        #[cfg(not(feature = "rocm"))]
        let (code_bytes, lowered_names): (Vec<u8>, HashMap<String, String>) = {
            let wanted_refs: Vec<&str> = entry_names.iter().map(String::as_str).collect();
            let target_arch = crate::jit::gpu_arch_flag(
                self.device.sm_major,
                self.device.sm_minor,
                arch_accelerated,
            );
            let library = library_headers_for(&source_text);
            let unit = crate::jit::compile_nvrtc(
                rel_path,
                &source_text,
                &target_arch,
                &[],
                &library,
                &wanted_refs,
            )
            .map_err(|e| {
                Fault::Unsupported(format!("NVRTC compile error for `{rel_path}`: {e}"))
            })?;
            (unit.cubin, unit.lowered_names)
        };
        #[cfg(feature = "rocm")]
        let (code_bytes, lowered_names): (Vec<u8>, HashMap<String, String>) = {
            let _ = arch_accelerated;
            let arch =
                crate::kernels_cuda::jit::cache::arch(self.device.ordinal).unwrap_or("gfx942");
            rocm_poem_unit(rel_path, source_text, arch, &entry_names)?
        };

        let mut module: dr::CUmodule = core::ptr::null_mut();
        // SAFETY: `code_bytes` is a valid CUBIN/HSACO compiled by NVRTC/hiprtc and this thread holds the device context.
        let code = unsafe { dr::cuModuleLoadData(&raw mut module, code_bytes.as_ptr().cast()) };
        if code != dr::CUresult::CUDA_SUCCESS {
            return Err(Fault::Device {
                call: "cuModuleLoadData(poem)",
                code: code as i32,
            });
        }

        let mut funcs = HashMap::with_capacity(entry_names.len());
        for entry in &entry_names {
            let mangled = lowered_names
                .get(entry)
                .map_or(entry.as_str(), String::as_str);
            let c_entry = CString::new(mangled).map_err(|_| {
                Fault::Unsupported(format!("invalid lowered entry `{mangled}` for `{entry}`"))
            })?;
            let mut func: dr::CUfunction = core::ptr::null_mut();
            // SAFETY: `module` is live and `c_entry` is NUL-terminated.
            let fcode = unsafe { dr::cuModuleGetFunction(&raw mut func, module, c_entry.as_ptr()) };
            if fcode != dr::CUresult::CUDA_SUCCESS {
                // SAFETY: unloading newly loaded module on error.
                unsafe {
                    let _ = dr::cuModuleUnload(module);
                }
                return Err(Fault::Device {
                    call: "cuModuleGetFunction(poem)",
                    code: fcode as i32,
                });
            }
            #[cfg(not(feature = "rocm"))]
            let configured_smem = {
                // SAFETY: `func` was just resolved from `module`; eager load avoids
                // lazy-load failures inside CUDA Graph capture.
                let lcode = unsafe { dr::cuFuncLoad(func) };
                if lcode != dr::CUresult::CUDA_SUCCESS {
                    // SAFETY: unloading newly loaded module on error.
                    unsafe {
                        let _ = dr::cuModuleUnload(module);
                    }
                    return Err(Fault::Device {
                        call: "cuFuncLoad(poem)",
                        code: lcode as i32,
                    });
                }
                let smem = merged.get(entry).copied().unwrap_or(0);
                if smem > 48 * 1024 {
                    // SAFETY: `func` is a live CUfunction handle.
                    let acode = unsafe {
                        dr::cuFuncSetAttribute(
                            func,
                            dr::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                            smem as i32,
                        )
                    };
                    if acode != dr::CUresult::CUDA_SUCCESS {
                        // SAFETY: unloading newly loaded module on error.
                        unsafe {
                            let _ = dr::cuModuleUnload(module);
                        }
                        return Err(Fault::Device {
                            call: "cuFuncSetAttribute(poem)",
                            code: acode as i32,
                        });
                    }
                    smem
                } else {
                    0
                }
            };
            #[cfg(feature = "rocm")]
            let configured_smem = 0u32;
            funcs.insert(entry.clone(), LoadedFunc::new(func, configured_smem, false));
        }

        self.modules.insert(mod_key, LoadedModule { module, funcs });
        Ok(())
    }

    /// Compiles a single entry (e.g. specialized C++ template instantiation)
    /// into `self.dynamic_modules` during pre-serving `sizing::active()` walks.
    #[cfg(feature = "device")]
    fn compile_dynamic_entry(
        &self,
        rel_path: &str,
        arch_accelerated: bool,
        entry: &str,
        smem: u32,
        wide_cluster: bool,
    ) -> Result<()> {
        self.compile_dynamic_entries(
            rel_path,
            arch_accelerated,
            &[(entry.to_owned(), smem, wide_cluster)],
        )
    }

    /// Compiles `entries` of one source into one module, each entry's
    /// `dynamic_modules` slot holding its function (the first slot the
    /// module, the rest a null handle that unloads nothing).
    #[cfg(feature = "device")]
    fn compile_dynamic_entries(
        &self,
        rel_path: &str,
        arch_accelerated: bool,
        entries: &[(String, u32, bool)],
    ) -> Result<()> {
        use crate::device::dr;
        let mod_key = poem_module_key(rel_path, arch_accelerated);
        let source_text = resolve_cuda_source_text(rel_path, self.allow_overlays)?;
        let entry_names: Vec<String> = entries.iter().map(|(e, _, _)| e.clone()).collect();
        #[cfg(not(feature = "rocm"))]
        let (code_bytes, lowered_names): (Vec<u8>, HashMap<String, String>) = {
            let wanted_refs: Vec<&str> = entry_names.iter().map(String::as_str).collect();
            let target_arch = crate::jit::gpu_arch_flag(
                self.device.sm_major,
                self.device.sm_minor,
                arch_accelerated,
            );
            let library = library_headers_for(&source_text);
            let unit = crate::jit::compile_nvrtc(
                rel_path,
                &source_text,
                &target_arch,
                &[],
                &library,
                &wanted_refs,
            )
            .map_err(|e| {
                Fault::Unsupported(format!("NVRTC compile error for `{rel_path}`: {e}"))
            })?;
            (unit.cubin, unit.lowered_names)
        };
        #[cfg(feature = "rocm")]
        let (code_bytes, lowered_names): (Vec<u8>, HashMap<String, String>) = {
            let _ = arch_accelerated;
            let arch =
                crate::kernels_cuda::jit::cache::arch(self.device.ordinal).unwrap_or("gfx942");
            rocm_poem_unit(rel_path, source_text, arch, &entry_names)?
        };

        let mut module: dr::CUmodule = core::ptr::null_mut();
        // SAFETY: `code_bytes` is a valid CUBIN/HSACO compiled by NVRTC/hiprtc and this thread holds the device context.
        let code = unsafe { dr::cuModuleLoadData(&raw mut module, code_bytes.as_ptr().cast()) };
        if code != dr::CUresult::CUDA_SUCCESS {
            return Err(Fault::Device {
                call: "cuModuleLoadData(poem_dyn)",
                code: code as i32,
            });
        }
        let mut found: Vec<(String, LoadedFunc)> = Vec::with_capacity(entries.len());
        for (entry, smem, wide_cluster) in entries {
            let mangled = lowered_names
                .get(entry)
                .map_or(entry.as_str(), String::as_str);
            let c_entry = CString::new(mangled).map_err(|_| {
                // SAFETY: unloading newly loaded module on error.
                unsafe {
                    let _ = dr::cuModuleUnload(module);
                }
                Fault::Unsupported(format!("invalid lowered entry `{mangled}` for `{entry}`"))
            })?;
            let mut func: dr::CUfunction = core::ptr::null_mut();
            // SAFETY: `module` is live and `c_entry` is NUL-terminated.
            let fcode = unsafe { dr::cuModuleGetFunction(&raw mut func, module, c_entry.as_ptr()) };
            if fcode != dr::CUresult::CUDA_SUCCESS {
                // SAFETY: unloading newly loaded module on error.
                unsafe {
                    let _ = dr::cuModuleUnload(module);
                }
                return Err(Fault::Device {
                    call: "cuModuleGetFunction(poem_dyn)",
                    code: fcode as i32,
                });
            }
            #[cfg(not(feature = "rocm"))]
            let (configured_smem, configured_wide) = {
                // SAFETY: `func` was just resolved from `module`; eager load avoids
                // lazy-load failures inside CUDA Graph capture.
                let lcode = unsafe { dr::cuFuncLoad(func) };
                if lcode != dr::CUresult::CUDA_SUCCESS {
                    // SAFETY: unloading newly loaded module on error.
                    unsafe {
                        let _ = dr::cuModuleUnload(module);
                    }
                    return Err(Fault::Device {
                        call: "cuFuncLoad(poem_dyn)",
                        code: lcode as i32,
                    });
                }
                let configured_smem = if *smem > 48 * 1024 {
                    // SAFETY: `func` is a live CUfunction handle.
                    let acode = unsafe {
                        dr::cuFuncSetAttribute(
                            func,
                            dr::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                            *smem as i32,
                        )
                    };
                    if acode != dr::CUresult::CUDA_SUCCESS {
                        // SAFETY: unloading newly loaded module on error.
                        unsafe {
                            let _ = dr::cuModuleUnload(module);
                        }
                        return Err(Fault::Device {
                            call: "cuFuncSetAttribute(poem_dyn)",
                            code: acode as i32,
                        });
                    }
                    *smem
                } else {
                    0
                };
                let configured_wide = if *wide_cluster {
                    // SAFETY: `func` is a live CUfunction handle.
                    let wcode = unsafe {
                        dr::cuFuncSetAttribute(
                            func,
                            dr::CUfunction_attribute::CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED,
                            1,
                        )
                    };
                    wcode == dr::CUresult::CUDA_SUCCESS
                } else {
                    false
                };
                (configured_smem, configured_wide)
            };
            #[cfg(feature = "rocm")]
            let (configured_smem, configured_wide) = {
                let _ = (smem, wide_cluster);
                (0u32, false)
            };
            found.push((
                entry.clone(),
                LoadedFunc::new(func, configured_smem, configured_wide),
            ));
        }
        if let Ok(mut guard) = self.dynamic_modules.lock() {
            let mut owner = Some(module);
            for (entry, lf) in found {
                let mut funcs = HashMap::with_capacity(1);
                funcs.insert(entry.clone(), lf);
                let module = owner.take().unwrap_or(core::ptr::null_mut());
                guard.insert((mod_key.clone(), entry), LoadedModule { module, funcs });
            }
        }
        Ok(())
    }

    /// Without a device there is nothing to compile: no walk defers.
    #[cfg(not(feature = "device"))]
    pub(crate) fn begin_deferring(&self) {}

    #[cfg(not(feature = "device"))]
    pub(crate) fn flush_deferred(&self) -> bool {
        false
    }

    /// The size-only walk from here names the dynamic entries arming will
    /// ask for instead of compiling each as it is met (`flush_deferred`).
    #[cfg(feature = "device")]
    pub(crate) fn begin_deferring(&self) {
        self.deferring
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// Compiles what the walk deferred, one module a source (a hiprtc or
    /// NVRTC compile pays its source's headers once, not once an entry).
    /// A source whose batch the compiler refuses compiles entry by entry, as
    /// a walk would have; returns whether an entry was declined there (a
    /// ROCm scratch spill), which leaves the walk's sizing to be redone
    /// over its fallback.
    #[cfg(feature = "device")]
    pub(crate) fn flush_deferred(&self) -> bool {
        self.deferring
            .store(false, std::sync::atomic::Ordering::Relaxed);
        let deferred = self
            .deferred
            .lock()
            .map(|mut d| std::mem::take(&mut *d))
            .unwrap_or_default();
        type DeferredUnitKey = (String, String, bool);
        type DeferredUnitEntries = Vec<(String, u32, bool)>;
        let mut by_unit: std::collections::BTreeMap<DeferredUnitKey, DeferredUnitEntries> =
            std::collections::BTreeMap::new();
        for (mod_key, rel_path, arch_acc, entry, smem, wide_cluster) in deferred {
            let have = self
                .dynamic_modules
                .lock()
                .ok()
                .is_some_and(|m| m.contains_key(&(mod_key.clone(), entry.clone())));
            let list = by_unit.entry((mod_key, rel_path, arch_acc)).or_default();
            if !have {
                if let Some((_, existing_smem, existing_wide)) =
                    list.iter_mut().find(|(e, _, _)| *e == entry)
                {
                    *existing_smem = (*existing_smem).max(smem);
                    *existing_wide |= wide_cluster;
                } else {
                    list.push((entry, smem, wide_cluster));
                }
            }
        }
        let mut declined = false;
        for ((mod_key, rel_path, arch_acc), entries) in by_unit {
            if entries.is_empty() {
                continue;
            }
            if self
                .compile_dynamic_entries(&rel_path, arch_acc, &entries)
                .is_ok()
            {
                continue;
            }
            for (entry, smem, wide_cluster) in entries {
                if let Err(e) =
                    self.compile_dynamic_entry(&rel_path, arch_acc, &entry, smem, wide_cluster)
                {
                    tracing::warn!(
                        "declining Tier-1 entry `{entry}` in `{rel_path}` after the size-only walk: {e}"
                    );
                    if let Ok(mut failed) = self.failed_dynamic_entries.lock() {
                        failed.insert((mod_key.clone(), entry));
                    }
                    declined = true;
                }
            }
        }
        declined
    }

    /// Interns a per-symbol `&'static str` slab key for `ctx.scratch_stream_zeroed`
    /// so every op's `ZEROED_SCRATCH` gets its own stream-scoped zeroed arena slab.
    #[cfg(feature = "device")]
    fn zeroed_slab_key(symbol: &str) -> &'static str {
        static KEYS: std::sync::OnceLock<std::sync::Mutex<HashMap<String, &'static str>>> =
            std::sync::OnceLock::new();
        let map = KEYS.get_or_init(|| std::sync::Mutex::new(HashMap::new()));
        let mut guard = map.lock().expect("zeroed_slab_key lock poisoned");
        if let Some(&key) = guard.get(symbol) {
            return key;
        }
        let leaked: &'static str = Box::leak(format!("poem.zeroed.{symbol}").into_boxed_str());
        guard.insert(symbol.to_owned(), leaked);
        leaked
    }

    /// Ensures every entry referenced by `plan` (including specialized C++
    /// template instantiations such as ROCm `pie_paged_decode_mfma<...>` and
    /// `pie_skinny_norm_bf16<...>`) is compiled and any `step_prepare` /
    /// `scratch_bytes` / `zeroed_bytes` device slabs are allocated before capture/serving.
    ///
    /// Returns `Ok(None)` if a missing entry or buffer would require JIT
    /// compilation or GPU allocation during active graph capture or serving,
    /// allowing the caller to decline cleanly to fallback.
    #[cfg(feature = "device")]
    #[allow(clippy::too_many_arguments)]
    fn ensure_plan_resources(
        &self,
        ctx: &crate::kernels_cuda::Ctx,
        spec_idx: usize,
        spec_symbol: &str,
        base_dir: &str,
        plan: &ConcreteLaunchPlan,
        op: &'static str,
        stream: *mut c_void,
        capturing: bool,
        serving: bool,
    ) -> std::result::Result<Option<PlanResources>, KernelError> {
        let mut needed_passes: Vec<(&str, &str, bool, u32, u32)> = Vec::new();
        if let Some(prep) = &plan.step_prepare {
            needed_passes.push((
                &prep.pass.source,
                &prep.pass.entry,
                prep.pass.arch_accelerated,
                prep.pass.max_dynamic_smem.max(prep.pass.shared_mem_bytes),
                prep.pass.cluster,
            ));
        }
        for pass_op in &plan.passes {
            if let PassOp::Launch(pass) = pass_op
                && pass.native.is_none()
            {
                needed_passes.push((
                    &pass.source,
                    &pass.entry,
                    pass.arch_accelerated,
                    pass.max_dynamic_smem.max(pass.shared_mem_bytes),
                    pass.cluster,
                ));
            }
        }
        for (src, entry, arch_acc, smem, cluster) in needed_passes {
            let rel_path = join_kernel_source(base_dir, src);
            let mod_key = poem_module_key(&rel_path, arch_acc);
            let already_static = self
                .modules
                .get(&mod_key)
                .is_some_and(|m| m.funcs.contains_key(entry));
            if !already_static {
                let dyn_key = (mod_key.clone(), entry.to_owned());
                let already_failed = self
                    .failed_dynamic_entries
                    .lock()
                    .ok()
                    .is_some_and(|s| s.contains(&dyn_key));
                if already_failed {
                    return Ok(None);
                }
                let already_dyn = self
                    .dynamic_modules
                    .lock()
                    .ok()
                    .is_some_and(|m| m.contains_key(&dyn_key));
                if !already_dyn {
                    if capturing || serving {
                        if serving {
                            tracing::warn!(
                                op,
                                entry,
                                rel_path,
                                "declining Tier-1 entry during serving because no load walk compiled it"
                            );
                        }
                        return Ok(None);
                    }
                    // The size-only walk names what arming will ask for; it is
                    // compiled after the walk, one module a source.
                    if crate::sizing::active()
                        && self.deferring.load(std::sync::atomic::Ordering::Relaxed)
                    {
                        if let Ok(mut deferred) = self.deferred.lock() {
                            deferred.push((
                                mod_key.clone(),
                                rel_path.clone(),
                                arch_acc,
                                entry.to_owned(),
                                smem,
                                cluster > 8,
                            ));
                        }
                        continue;
                    }
                    if let Err(e) =
                        self.compile_dynamic_entry(&rel_path, arch_acc, entry, smem, cluster > 8)
                    {
                        // On ROCm, hiprtc code objects that spill into scratch are refused by
                        // `refuse_late_buffers`. Decline cleanly so the laminar cover tree
                        // falls back to a non-scratch variant or unfused primitives instead
                        // of failing the model load.
                        let err_text = e.to_string();
                        let is_rocm_scratch = cfg!(feature = "rocm")
                            && (err_text.contains("scratch")
                                || err_text.contains("asks the HIP runtime"));
                        if is_rocm_scratch {
                            tracing::warn!(
                                "declining Tier-1 entry `{entry}` in `{rel_path}` due to HIP scratch: {err_text}"
                            );
                            if let Ok(mut failed) = self.failed_dynamic_entries.lock() {
                                failed.insert(dyn_key);
                            }
                            return Ok(None);
                        }
                        return Err(KernelError::Backend {
                            op,
                            detail: format!("compile entry `{entry}` in `{rel_path}`: {err_text}"),
                        });
                    }
                }
            }
            #[cfg(all(feature = "cuda", not(feature = "rocm")))]
            if !capturing && (smem > 48 * 1024 || cluster > 8) {
                let configure_fn = |lf: &LoadedFunc| -> std::result::Result<(), KernelError> {
                    if smem > 48 * 1024 {
                        lf.ensure_smem(entry, smem, false)?;
                    }
                    if cluster > 8 {
                        let _ = lf.ensure_wide_cluster(entry, false);
                    }
                    Ok(())
                };
                if let Some(lf) = self.modules.get(&mod_key).and_then(|m| m.funcs.get(entry)) {
                    configure_fn(lf)?;
                } else if let Ok(guard) = self.dynamic_modules.lock()
                    && let Some(lf) = guard
                        .get(&(mod_key.clone(), entry.to_owned()))
                        .and_then(|loaded| loaded.funcs.get(entry))
                {
                    configure_fn(lf)?;
                }
            }
            #[cfg(not(all(feature = "cuda", not(feature = "rocm"))))]
            let _ = cluster;
        }

        let step_plan_override = if let Some(prep) = &plan.step_prepare {
            let need = prep.plan_bytes.max(64) as usize;
            let aligned = need.next_multiple_of(256);
            let stride = if capturing || serving {
                self.step_plan_stride
                    .load(std::sync::atomic::Ordering::Relaxed)
            } else {
                self.step_plan_stride
                    .fetch_max(aligned, std::sync::atomic::Ordering::Relaxed)
                    .max(aligned)
            };
            let pool_bytes = stride.saturating_mul(STEP_PLAN_SLOTS);
            if stride >= aligned
                && pool_bytes > 0
                && let Ok(base) = ctx.scratch_stream(op, "poem.step_plan.pool", pool_bytes)
                && !base.is_null()
            {
                let slot = {
                    let mut st =
                        self.step_plan_pool_state
                            .lock()
                            .map_err(|_| KernelError::Backend {
                                op,
                                detail: "step_plan_pool_state mutex poisoned".into(),
                            })?;
                    let s_key = stream as u64;
                    if let Some(&existing) = st.slot_of.get(&(s_key, prep.key.clone())) {
                        existing
                    } else {
                        let cur = st.next_slot.entry(s_key).or_insert(0);
                        let chosen = *cur % STEP_PLAN_SLOTS;
                        *cur = cur.wrapping_add(1);
                        st.slot_of
                            .retain(|(st_id, _), slot| !(*st_id == s_key && *slot == chosen));
                        st.slot_of.insert((s_key, prep.key.clone()), chosen);
                        chosen
                    }
                };
                Some(((base as u64) + (slot * stride) as u64, slot))
            } else {
                let mut map = self
                    .dynamic_step_plans
                    .lock()
                    .map_err(|_| KernelError::Backend {
                        op,
                        detail: "dynamic_step_plans mutex poisoned".into(),
                    })?;
                let slab = (prep.key.clone(), stream as u64);
                let needs_alloc = map.get(&slab).is_none_or(|b| b.bytes() < need);
                if needs_alloc {
                    if capturing || serving {
                        if serving {
                            tracing::warn!(
                                op,
                                key = %prep.key,
                                need,
                                stride,
                                "declining Tier-1 step_prepare during serving due to missing plan slab"
                            );
                        }
                        return Ok(None);
                    }
                    let buf = Buffer::zeroed(need).map_err(|e| KernelError::Backend {
                        op,
                        detail: format!("alloc step_plan failed: {e}"),
                    })?;
                    if let Some(old) = map.insert(slab, buf)
                        && let Ok(mut retired) = self.retired_slabs.lock()
                    {
                        retired.push(old);
                    }
                }
                None
            }
        } else {
            None
        };

        let scratch_override_ptr = if plan.scratch_bytes > 0 {
            let need = plan.scratch_bytes as usize;
            if let Ok(ptr) = ctx.scratch_stream(op, "poem.configure.scratch", need)
                && !ptr.is_null()
            {
                ptr as u64
            } else {
                let mut guard = self
                    .dynamic_scratch
                    .lock()
                    .map_err(|_| KernelError::Backend {
                        op,
                        detail: "dynamic_scratch mutex poisoned".into(),
                    })?;
                let at = stream as u64;
                let needs_alloc = guard.get(&at).is_none_or(|b| b.bytes() < need);
                if needs_alloc {
                    if capturing || serving {
                        return Ok(None);
                    }
                    let buf = Buffer::zeroed(need).map_err(|e| KernelError::Backend {
                        op,
                        detail: format!("alloc scratch failed: {e}"),
                    })?;
                    if let Some(old) = guard.insert(at, buf)
                        && let Ok(mut retired) = self.retired_slabs.lock()
                    {
                        retired.push(old);
                    }
                }
                guard.get(&at).map_or(0, Buffer::ptr)
            }
        } else {
            0
        };

        let zeroed_override_ptr = if plan.zeroed_bytes > 0 {
            let need = plan.zeroed_bytes as usize;
            let zeroed_key = Self::zeroed_slab_key(spec_symbol);
            #[cfg(not(feature = "rocm"))]
            let arena_zeroed = ctx
                .scratch_stream_zeroed(op, zeroed_key, need)
                .ok()
                .filter(|ptr| !ptr.is_null())
                .map(|ptr| ptr as u64);
            #[cfg(feature = "rocm")]
            let arena_zeroed: Option<u64> = {
                let _ = zeroed_key;
                None
            };
            if let Some(ptr) = arena_zeroed {
                ptr
            } else {
                let mut map = self
                    .dynamic_zeroed
                    .lock()
                    .map_err(|_| KernelError::Backend {
                        op,
                        detail: "dynamic_zeroed mutex poisoned".into(),
                    })?;
                let slab_key = (spec_idx, stream as u64);
                let needs_alloc = map.get(&slab_key).is_none_or(|b| b.bytes() < need);
                if needs_alloc {
                    if capturing || serving {
                        return Ok(None);
                    }
                    let buf = Buffer::zeroed(need).map_err(|e| KernelError::Backend {
                        op,
                        detail: format!("alloc zeroed scratch failed: {e}"),
                    })?;
                    if let Some(old) = map.insert(slab_key, buf)
                        && let Ok(mut retired) = self.retired_slabs.lock()
                    {
                        retired.push(old);
                    }
                }
                map.get(&slab_key).map_or(0, Buffer::ptr)
            }
        } else {
            0
        };

        Ok(Some(PlanResources {
            step_plan: step_plan_override,
            scratch_ptr: scratch_override_ptr,
            zeroed_ptr: zeroed_override_ptr,
        }))
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_poem_configure(
        &self,
        run: &mut Run<'_>,
        cover_id: CoverId,
        spec_idx: usize,
        spec: &KernelSpec,
        call: &BoundCall,
        cfg: &PoemConfigureSpec,
        rows: u32,
    ) -> std::result::Result<bool, KernelError> {
        #[cfg(feature = "device")]
        {
            let slots = self.slots.get(&call.symbol);
            let kv_slot_vid = find_in_slot(call, slots, "cache")
                .or_else(|| find_in_slot(call, slots, "kv"))
                .filter(|&vid| run.kv_table_and_pool(vid).is_some());
            let kv_info = kv_slot_vid.and_then(|vid| run.kv_table_and_pool(vid));
            let plan_vid = find_in_slot(call, slots, "plan");
            let mask_vid = find_in_slot(call, slots, "mask");
            let is_decode_opt = plan_vid.map(|p| run.is_decode_plan(p));
            let mask_bits_ptr = if let Some(m) = mask_vid {
                if !run.is_port_value(m) {
                    return Ok(false);
                }
                run.applied_masks(Some(m)).map_or(0, |t| t.ptr)
            } else {
                0
            };
            if kv_info.is_some() && mask_bits_ptr != 0 {
                let mask_ready = run.mask_indptr().is_some()
                    && (!is_decode_opt.unwrap_or(false) || run.mask_origin().is_some());
                if !mask_ready {
                    return Ok(false);
                }
            }

            let lane_shaped = call
                .outs
                .iter()
                .flatten()
                .any(|&v| run.unwindowed_shaped(v));
            let expert_shaped = call.outs.iter().flatten().any(|&v| run.expert_shaped(v));
            let voxel_shaped = call.outs.iter().flatten().any(|&v| run.voxel_shaped(v));
            let unwindowed = lane_shaped || expert_shaped || voxel_shaped;
            let first_out_id = call.outs.iter().flatten().next().copied();
            let fan = first_out_id.map_or(1, |v| run.plane_fan(v).max(1));
            let first_out_rows = first_out_id.map(|v| run.tensor(v).rows);
            let stage_ptr = if unwindowed {
                0
            } else if kv_info.is_some() {
                if run.is_absolute_base() {
                    match run.ctx().stage() {
                        crate::kernels_cuda::ArgValue::Ptr(p) => p,
                        _ => 0,
                    }
                } else {
                    0
                }
            } else {
                match run.ctx().stage() {
                    crate::kernels_cuda::ArgValue::Ptr(p) => p,
                    _ => 0,
                }
            };
            let span = run.window().span();
            let live_rows = if unwindowed {
                let raw = first_out_rows.unwrap_or(rows).max(1);
                (raw / fan).max(1)
            } else if span.rows > 0 {
                span.rows
            } else {
                rows.max(1)
            };
            // An eager launch with no device window has nothing to stop its
            // grid at the window's rows: a grid at the standing ceiling would
            // write the rows past them, into the planes' and the pages' next.
            let eager_unstaged =
                stage_ptr == 0 && !crate::device::alloc::is_capturing(run.ctx().stream());
            let bucket_rows = if kv_info.is_some() && eager_unstaged {
                live_rows
            } else if kv_info.is_some() {
                run.window_bucket_rows(live_rows)
            } else if unwindowed {
                live_rows
            } else if stage_ptr != 0 {
                let raw = first_out_rows.unwrap_or(run.ctx().pad().bucket);
                (raw / fan).max(live_rows)
            } else {
                run.ctx().pad().bucket.max(live_rows)
            };

            let max_lanes = if kv_info.is_some() {
                run.lane_bound(bucket_rows)
            } else {
                0
            };
            let (seg_count, seg_cap, seg_max_rows, extra_ptr) =
                if call.symbol == "fused.lora_shrink_expand" {
                    match run.segments() {
                        Some(seg) if seg.count == 0 => return Ok(true),
                        Some(seg) => (seg.count, seg.cap, seg.max_rows, seg.list.ptr),
                        None => (0, 0, 0, 0),
                    }
                } else {
                    (0, 0, 0, 0)
                };
            let routes_vid = find_in_slot(call, slots, "routes");
            let mode_hash = if call.symbol == "fused.lora_shrink_expand" {
                (u64::from(seg_count))
                    ^ (u64::from(seg_cap) << 16)
                    ^ (u64::from(seg_max_rows) << 32)
            } else if kv_info.is_some() {
                hash_primitive_call(run, call, kv_slot_vid, None)
                    ^ (u64::from(is_decode_opt.unwrap_or(false)) << 1)
                    ^ (u64::from(mask_bits_ptr != 0) << 2)
                    ^ (u64::from(max_lanes) << 8)
            } else if let Some(rv) = routes_vid {
                let mut h = u64::from(run.tensor(rv).rows);
                for (shift, slot_name) in [(24u32, "bank"), (28u32, "down")] {
                    if let Some(bv) = find_in_slot(call, slots, slot_name) {
                        let tbl = run.bank_table(bv);
                        let bits = u64::from(tbl.streams())
                            | (u64::from(tbl.tabled()) << 1)
                            | (u64::from(tbl.hits != 0) << 2);
                        h ^= bits << shift;
                    }
                }
                h
            } else {
                0
            };
            let cache_key = (cover_id.0, bucket_rows, fan, mode_hash);
            let cached = self
                .configured_plans
                .lock()
                .ok()
                .and_then(|g| g.get(&cache_key).cloned());
            let plan_opt = match cached {
                Some(existing) => existing,
                None => {
                    let mut call_snap =
                        build_call_snapshot_from_run(run, call, slots, bucket_rows, fan);
                    if call.symbol == "fused.lora_shrink_expand" {
                        call_snap
                            .attrs
                            .insert("seg_count".into(), BoundAttr::U32(seg_count));
                        call_snap
                            .attrs
                            .insert("seg_cap".into(), BoundAttr::U32(seg_cap));
                        call_snap
                            .attrs
                            .insert("seg_max_rows".into(), BoundAttr::U32(seg_max_rows));
                    }
                    if let Some((_, pool)) = kv_info {
                        if let Some(is_dec) = is_decode_opt {
                            call_snap
                                .attrs
                                .entry("is_decode".into())
                                .or_insert(BoundAttr::Bool(is_dec));
                        }
                        call_snap
                            .attrs
                            .entry("has_mask".into())
                            .or_insert(BoundAttr::Bool(mask_bits_ptr != 0));
                        call_snap
                            .attrs
                            .entry("causal".into())
                            .or_insert(BoundAttr::Bool(true));
                        call_snap
                            .attrs
                            .entry("max_lanes".into())
                            .or_insert(BoundAttr::U32(max_lanes));
                        call_snap
                            .attrs
                            .entry("hnd_layout".into())
                            .or_insert(BoundAttr::Bool(pool.layout != 0));
                        if !call_snap.attrs.contains_key("q_heads")
                            && let Some(BoundAttr::U32(hd)) =
                                call_snap.attrs.get("head_dim").cloned()
                            && hd > 0
                            && let Some(&q_cols) = call_snap.cols.get("q")
                            && q_cols.is_multiple_of(hd)
                        {
                            call_snap
                                .attrs
                                .insert("q_heads".into(), BoundAttr::U32(q_cols / hd));
                        }
                    }
                    let dev_snap = dev_snapshot(&self.device);
                    let computed = match poem::star::pattern::eval_configure_variants(
                        cfg, &call_snap, &dev_snap,
                    ) {
                        Ok(plan) => plan,
                        Err(e) => {
                            tracing::warn!(
                                "configure() declined cleanly for `{}`: {e}",
                                call.symbol
                            );
                            None
                        }
                    };
                    if let Ok(mut g) = self.configured_plans.lock() {
                        g.insert(cache_key, computed.clone());
                    }
                    computed
                }
            };
            let Some(plan) = plan_opt else {
                return Ok(false);
            };
            #[cfg(feature = "rocm")]
            if plan_requires_cuda_only(&plan) {
                return Ok(false);
            }
            let stream = run.ctx().stream();
            let capturing = crate::device::alloc::is_capturing(stream);
            let serving = crate::device::alloc::is_serving();
            let Some(PlanResources {
                step_plan: step_plan_override,
                scratch_ptr: scratch_override_ptr,
                zeroed_ptr: zeroed_override_ptr,
            }) = self.ensure_plan_resources(
                run.ctx(),
                spec_idx,
                &spec.symbol,
                &cfg.base_dir,
                &plan,
                "poem_configure",
                stream,
                capturing,
                serving,
            )?
            else {
                return Ok(false);
            };
            let seq_kv_meta_ptr = if let Some((table, pool)) = kv_info {
                let Some(ptr) = self.resolve_seq_kv_meta_ptr(
                    run,
                    table,
                    &pool,
                    stage_ptr,
                    span.lanes,
                    mask_bits_ptr,
                    stream,
                    capturing,
                    serving,
                    "poem_configure",
                )?
                else {
                    return Ok(false);
                };
                if crate::sizing::active() {
                    return Ok(true);
                }
                ptr
            } else {
                0
            };
            let kv_pool_mode = if spec.whole_pool {
                KvPoolMode::Whole
            } else {
                KvPoolMode::Auto
            };
            if kv_pool_mode == KvPoolMode::Whole {
                for slot_name in ["cache", "entries"] {
                    if let Some(vid) = find_in_slot(call, slots, slot_name)
                        && run.kv_table_and_pool(vid).is_some()
                        && run.pool_whole(vid).is_none()
                    {
                        return Ok(false);
                    }
                }
            }
            let meta = PrimitiveMeta {
                kv_cache: kv_slot_vid,
                kv_pool_mode,
                live_rows,
                mask_bits_ptr,
                extra_ptr,
                ..Default::default()
            };
            self.dispatch_concrete_plan_with_meta(
                run,
                cover_id,
                spec_idx,
                spec,
                call,
                &cfg.base_dir,
                &plan,
                unwindowed,
                stage_ptr,
                live_rows,
                bucket_rows,
                seq_kv_meta_ptr,
                step_plan_override,
                scratch_override_ptr,
                zeroed_override_ptr,
                meta,
            )
        }
        #[cfg(not(feature = "device"))]
        {
            let _ = (run, cover_id, spec_idx, spec, call, cfg, rows);
            Ok(false)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_concrete_plan(
        &self,
        run: &mut Run<'_>,
        cover_id: CoverId,
        spec_idx: usize,
        spec: &KernelSpec,
        call: &BoundCall,
        base_dir: &str,
        plan: &ConcreteLaunchPlan,
        lane_shaped: bool,
        stage_ptr: u64,
        live_rows: u32,
        bucket_rows: u32,
    ) -> std::result::Result<bool, KernelError> {
        self.dispatch_concrete_plan_with_meta(
            run,
            cover_id,
            spec_idx,
            spec,
            call,
            base_dir,
            plan,
            lane_shaped,
            stage_ptr,
            live_rows,
            bucket_rows,
            0,
            None,
            0,
            0,
            PrimitiveMeta::default(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_concrete_plan_with_meta(
        &self,
        run: &mut Run<'_>,
        cover_id: CoverId,
        spec_idx: usize,
        spec: &KernelSpec,
        call: &BoundCall,
        base_dir: &str,
        plan: &ConcreteLaunchPlan,
        lane_shaped: bool,
        stage_ptr: u64,
        live_rows: u32,
        bucket_rows: u32,
        seq_kv_meta_ptr: u64,
        step_plan_override: Option<(u64, usize)>,
        scratch_override_ptr: u64,
        zeroed_override_ptr: u64,
        meta: PrimitiveMeta,
    ) -> std::result::Result<bool, KernelError> {
        #[cfg(feature = "device")]
        {
            #[cfg(feature = "rocm")]
            if plan_requires_cuda_only(plan) {
                return Ok(false);
            }
            // A plan that writes a recurrent pool's rows (`RS_WRITE`)
            // declines a fire whose rows it cannot take, as `configure`
            // returning None would: the cover falls through to its children.
            if plan_writes_rs(plan) && !rs_write_takes(run, call) {
                return Ok(false);
            }
            // Pre-validate every pass's TMA base pointers, MemsetZero bounds,
            // and capture-patch compatibility BEFORE Pass 0 touches the stream,
            // so any misaligned/unresolvable operand declines cleanly to fallback.
            if !crate::sizing::active() {
                let slots = self.slots.get(&call.symbol);
                let capturing = crate::device::alloc::is_capturing(run.ctx().stream());
                let (cover_scratch_ptr, cover_scratch_bytes) = run.cover_scratch(cover_id);
                let eff_scratch_ptr = if scratch_override_ptr != 0 {
                    scratch_override_ptr
                } else {
                    cover_scratch_ptr
                };
                let eff_scratch_cap = if scratch_override_ptr != 0 {
                    plan.scratch_bytes
                } else {
                    cover_scratch_bytes
                };
                let eff_zeroed_ptr = if zeroed_override_ptr != 0 {
                    zeroed_override_ptr
                } else {
                    self.zeroed_slabs.get(&spec_idx).map_or(0, Buffer::ptr)
                };
                let eff_zeroed_cap = if zeroed_override_ptr != 0 {
                    plan.zeroed_bytes
                } else {
                    self.zeroed_slabs
                        .get(&spec_idx)
                        .map_or(0, |b| b.bytes() as u64)
                };
                let validate_launch = |pass: &LaunchPass| -> bool {
                    let uses_device_window = stage_ptr != 0
                        && pass
                            .args
                            .iter()
                            .any(|a| matches!(a, LaunchArg::DeviceWindowPtr));
                    let has_struct_arg = pass.args.iter().any(|a| {
                        matches!(
                            a,
                            LaunchArg::StateRows { .. }
                                | LaunchArg::TmaMap { .. }
                                | LaunchArg::TmaNull
                        )
                    });
                    let patches_struct = capturing
                        && !lane_shaped
                        && !uses_device_window
                        && has_struct_arg
                        && pass.args.iter().any(LaunchArg::needs_graph_patch);
                    // Every TMA map's target resolves (only a CUDA build lays one).
                    #[cfg(all(feature = "cuda", not(feature = "rocm")))]
                    let maps_resolve = pass.args.iter().all(|arg| match arg {
                        LaunchArg::TmaMap {
                            slot,
                            plane,
                            dims,
                            strides,
                            byte_offset,
                            from_expert_window,
                            ..
                        } => resolve_tma_map_target(
                            run,
                            call,
                            slots,
                            slot,
                            *plane,
                            *dims,
                            *strides,
                            *byte_offset,
                            *from_expert_window,
                            eff_scratch_ptr,
                            eff_zeroed_ptr,
                            meta,
                        )
                        .is_some(),
                        _ => true,
                    });
                    #[cfg(not(all(feature = "cuda", not(feature = "rocm"))))]
                    let maps_resolve = true;
                    // A native pass: its entry linked, and no pointer a captured
                    // graph would patch per replay (its launches keep their own).
                    let native_ok = pass.native.as_deref().is_none_or(|name| {
                        native_entry_linked(name)
                            && !(capturing
                                && !lane_shaped
                                && !uses_device_window
                                && pass.args.iter().any(LaunchArg::needs_graph_patch))
                    });
                    !patches_struct && maps_resolve && native_ok
                };
                if let Some(prep) = &plan.step_prepare
                    && !validate_launch(&prep.pass)
                {
                    return Ok(false);
                }
                for op in &plan.passes {
                    match op {
                        PassOp::Launch(pass) => {
                            if !validate_launch(pass) {
                                return Ok(false);
                            }
                        }
                        PassOp::MemsetZero(mz) if mz.bytes > 0 => {
                            let (base_ptr, cap) = if mz.slot == "SCRATCH" {
                                (eff_scratch_ptr, eff_scratch_cap)
                            } else if mz.slot == "ZEROED_SCRATCH" {
                                (eff_zeroed_ptr, eff_zeroed_cap)
                            } else {
                                find_out_slot(call, slots, &mz.slot)
                                    .or_else(|| find_in_slot(call, slots, &mz.slot))
                                    .filter(|&v| run.resolvable(v))
                                    .map_or((0, 0), |v| {
                                        let t = run.tensor(v);
                                        let bpe =
                                            poem_compiler::arena::elem_bytes(t.dtype).unwrap_or(1);
                                        (
                                            t.ptr,
                                            u64::from(t.rows)
                                                .saturating_mul(u64::from(t.width))
                                                .saturating_mul(bpe),
                                        )
                                    })
                            };
                            if base_ptr == 0
                                || mz.offset.checked_add(mz.bytes).is_none_or(|end| end > cap)
                            {
                                return Ok(false);
                            }
                        }
                        PassOp::MemsetZero(_) | PassOp::BlasGemm(_) => {}
                    }
                }
            }
            let span = run.window().span();
            let gathered = run.window().gathered.is_some();
            let step_plan_ptr = if let Some(prep) = &plan.step_prepare {
                let ptr = if let Some((override_ptr, _)) = step_plan_override {
                    override_ptr
                } else {
                    self.dynamic_step_plans
                        .lock()
                        .ok()
                        .and_then(|m| {
                            m.get(&(prep.key.clone(), run.ctx().stream() as u64))
                                .map(Buffer::ptr)
                        })
                        .or_else(|| {
                            self.step_plans
                                .get(&prep.key)
                                .and_then(|s| s.device.as_ref())
                                .map(Buffer::ptr)
                        })
                        .unwrap_or(0)
                };
                // Track the exact last writer `(stage_key, lane_offset, lanes,
                // gathered, capture_epoch, stream)` of `prep.key`'s shared slab.
                // On a whole-fire armed body (`run.is_whole_fire()`), every region's
                // `live_at(region, 0)` holds the identical whole-fire window across
                // all layers, so collapsing `stage_ptr != 0` to `1` lets all layers
                // share a single `step_prepare` launch. On moving-window / mixed-fire
                // bodies (`!run.is_whole_fire()`), keep the full `stage_ptr` so
                // distinct window segments never collide and skip `step_prepare`.
                let capture_epoch = crate::device::graph::active_capture_epoch();
                let stage_key = if stage_ptr != 0 && run.is_whole_fire() {
                    1u64
                } else {
                    stage_ptr
                };
                let kv_table_key = meta
                    .kv_cache
                    .and_then(|vid| run.kv_table_and_pool(vid))
                    .map_or(0u32, |(t, _)| t + 1);
                let stream_id = run.ctx().stream() as u64;
                let writer = (
                    stage_key,
                    span.lane_offset,
                    span.lanes,
                    gathered,
                    capture_epoch,
                    stream_id,
                    kv_table_key,
                );
                let should_run = if let Some((_, slot)) = step_plan_override {
                    self.step_plan_pool_state
                        .lock()
                        .map(|mut st| {
                            let same = st
                                .written
                                .get(&(stream_id, slot))
                                .is_some_and(|(k, w)| k == &prep.key && *w == writer);
                            if !same {
                                st.written
                                    .insert((stream_id, slot), (prep.key.clone(), writer));
                            }
                            !same
                        })
                        .unwrap_or(true)
                } else {
                    self.prepared_step_keys
                        .lock()
                        .map(|mut keys| {
                            let same = keys.get(&prep.key).copied() == Some(writer);
                            if !same {
                                keys.insert(prep.key.clone(), writer);
                            }
                            !same
                        })
                        .unwrap_or(true)
                };
                if should_run {
                    self.launch_one_pass(
                        run,
                        cover_id,
                        spec_idx,
                        spec,
                        call,
                        base_dir,
                        &prep.pass,
                        lane_shaped,
                        stage_ptr,
                        live_rows,
                        bucket_rows,
                        ptr,
                        seq_kv_meta_ptr,
                        scratch_override_ptr,
                        zeroed_override_ptr,
                        meta,
                    )?;
                }
                ptr
            } else {
                0
            };

            for op in &plan.passes {
                match op {
                    PassOp::Launch(pass) => {
                        self.launch_one_pass(
                            run,
                            cover_id,
                            spec_idx,
                            spec,
                            call,
                            base_dir,
                            pass,
                            lane_shaped,
                            stage_ptr,
                            live_rows,
                            bucket_rows,
                            step_plan_ptr,
                            seq_kv_meta_ptr,
                            scratch_override_ptr,
                            zeroed_override_ptr,
                            meta,
                        )?;
                    }
                    PassOp::BlasGemm(bg) => {
                        let is_strided = matches!(bg.kind, BlasGemmKind::StridedBatched { .. });
                        if !is_strided && !bg.trans_b {
                            return Ok(false);
                        }
                        let slots = self.slots.get(&call.symbol);
                        let b_vid = if bg.b == "SCRATCH" {
                            None
                        } else {
                            find_in_slot(call, slots, &bg.b)
                        };
                        let is_dense_kind = matches!(
                            bg.kind,
                            BlasGemmKind::Bf16
                                | BlasGemmKind::F32Out
                                | BlasGemmKind::LmHead
                                | BlasGemmKind::StridedBatched { .. }
                        );
                        if is_dense_kind && b_vid.is_some_and(|v| !run.is_dense_weight(v)) {
                            return Ok(false);
                        }
                        let (scratch_ptr, scratch_bytes) = if scratch_override_ptr != 0 {
                            (scratch_override_ptr, plan.scratch_bytes)
                        } else {
                            run.cover_scratch(cover_id)
                        };
                        let resolve_tensor =
                            |name: &str,
                             is_out: bool,
                             rows: u32,
                             cols: u32,
                             fallback_dt: dtype::Dtype|
                             -> Option<crate::kernels_cuda::Tensor> {
                                if name == "SCRATCH" {
                                    let row_b =
                                        fallback_dt.row_bytes(cols).unwrap_or(cols as u64 * 2);
                                    let need = rows as u64 * row_b;
                                    if scratch_ptr == 0 || scratch_bytes < need {
                                        return None;
                                    }
                                    return Some(crate::kernels_cuda::Tensor::new(
                                        scratch_ptr,
                                        rows,
                                        cols,
                                        fallback_dt,
                                    ));
                                }
                                let vid = if is_out {
                                    find_out_slot(call, slots, name)
                                } else {
                                    find_in_slot(call, slots, name)
                                }?;
                                if !run.resolvable(vid) {
                                    return None;
                                }
                                Some(run.tensor(vid))
                            };
                        let b_rows = match bg.kind {
                            BlasGemmKind::StridedBatched { batch } => bg.n.saturating_mul(batch),
                            _ => bg.n,
                        };
                        let Some(b_t) =
                            resolve_tensor(&bg.b, false, b_rows, bg.k, dtype::Dtype::Bf16)
                        else {
                            return Ok(false);
                        };
                        let Some(a_t) = resolve_tensor(&bg.a, false, bg.m, bg.k, b_t.dtype) else {
                            return Ok(false);
                        };
                        let out_fallback_dt = match bg.kind {
                            BlasGemmKind::F32Out => dtype::Dtype::F32,
                            _ => a_t.dtype,
                        };
                        let Some(mut out_t) =
                            resolve_tensor(&bg.out, true, bg.m, bg.n, out_fallback_dt)
                        else {
                            return Ok(false);
                        };
                        #[cfg(feature = "cuda")]
                        let fp8_scales_ptr: Option<u64> = match bg.kind {
                            BlasGemmKind::Fp8Block { gran: 128 } => {
                                if b_t.dtype != dtype::Dtype::E4m3
                                    || a_t.dtype != dtype::Dtype::Bf16
                                    || out_t.dtype != dtype::Dtype::Bf16
                                {
                                    return Ok(false);
                                }
                                let s_vid = find_in_slot(call, slots, "scales")
                                    .or_else(|| find_in_slot(call, slots, "block_scales"));
                                let ptr = s_vid
                                    .filter(|&v| run.resolvable(v))
                                    .map(|v| run.tensor(v))
                                    .filter(|s| {
                                        s.dtype == dtype::Dtype::U8
                                            && s.width > 0
                                            && a_t.width.div_ceil(s.width) == 128
                                    })
                                    .map(|s| s.ptr)
                                    .or_else(|| {
                                        b_vid.map(|v| run.weight_aux_ptr(v, 0)).filter(|&p| p != 0)
                                    });
                                let Some(p) = ptr else {
                                    return Ok(false);
                                };
                                Some(p)
                            }
                            BlasGemmKind::Fp8Block { .. } => return Ok(false),
                            BlasGemmKind::MxFp8 => {
                                if b_t.dtype != dtype::Dtype::E4m3
                                    || a_t.dtype != dtype::Dtype::Bf16
                                    || out_t.dtype != dtype::Dtype::Bf16
                                {
                                    return Ok(false);
                                }
                                let ptr = b_vid
                                    .and_then(|v| run.fp8_mx_atoms(v))
                                    .map(|t| t.ptr)
                                    .or_else(|| {
                                        find_in_slot(call, slots, "scales")
                                            .or_else(|| find_in_slot(call, slots, "block_scales"))
                                            .filter(|&v| run.resolvable(v))
                                            .map(|v| run.tensor(v))
                                            .filter(|s| {
                                                s.dtype == dtype::Dtype::U8
                                                    && s.width > 0
                                                    && a_t.width == s.width.saturating_mul(32)
                                            })
                                            .map(|s| s.ptr)
                                    });
                                let Some(p) = ptr else {
                                    return Ok(false);
                                };
                                Some(p)
                            }
                            _ => None,
                        };
                        #[cfg(not(feature = "cuda"))]
                        if matches!(
                            bg.kind,
                            BlasGemmKind::StridedBatched { .. }
                                | BlasGemmKind::Fp8Block { .. }
                                | BlasGemmKind::MxFp8
                        ) {
                            return Ok(false);
                        }
                        if matches!(bg.kind, BlasGemmKind::StridedBatched { batch: 0 }) {
                            return Ok(false);
                        }
                        // A size-only walk runs a plain product's own path, which
                        // plans it and launches nothing (`hip/lt.rs`, `hip/blas.rs`,
                        // `cublas.rs` under `sizing::active()`), so the slabs it takes
                        // (`linear.lt_workspace`) are sized under the key the built-in
                        // arm takes them by. Skipped, the walk laid the workspace at
                        // 0 bytes and the first served fire refused the product.
                        if crate::sizing::active()
                            && !matches!(
                                bg.kind,
                                BlasGemmKind::Bf16 | BlasGemmKind::F32Out | BlasGemmKind::LmHead
                            )
                        {
                            continue;
                        }
                        let mut run_gemm = || match bg.kind {
                            BlasGemmKind::Bf16 => Some(
                                crate::kernels_cuda::linear::gemm::matmul(
                                    run.ctx(),
                                    a_t,
                                    b_t,
                                    &mut out_t,
                                )
                                .map(|()| true),
                            ),
                            BlasGemmKind::F32Out => Some(
                                crate::kernels_cuda::linear::gemm::matmul_f32(
                                    run.ctx(),
                                    a_t,
                                    b_t,
                                    &mut out_t,
                                )
                                .map(|()| true),
                            ),
                            BlasGemmKind::LmHead => Some(
                                crate::kernels_cuda::linear::gemm::lm_head(
                                    run.ctx(),
                                    a_t,
                                    b_t,
                                    &mut out_t,
                                )
                                .map(|()| true),
                            ),
                            BlasGemmKind::StridedBatched { batch } => {
                                #[cfg(feature = "cuda")]
                                {
                                    if a_t.dtype != dtype::Dtype::Bf16
                                        || b_t.dtype != dtype::Dtype::Bf16
                                        || out_t.dtype != dtype::Dtype::Bf16
                                    {
                                        None
                                    } else if bg.trans_b
                                        && (bg.m == 1 || out_t.rows == 1)
                                        && a_t.width == batch.saturating_mul(bg.k)
                                        && out_t.width == batch.saturating_mul(bg.n)
                                        && u64::from(b_t.rows) * u64::from(b_t.width)
                                            == u64::from(batch) * u64::from(bg.n) * u64::from(bg.k)
                                    {
                                        Some(
                                            crate::kernels_cuda::linear::moe::matmul_grouped_strided(
                                                run.ctx(),
                                                a_t,
                                                b_t,
                                                &mut out_t,
                                                batch,
                                            )
                                            .map(|()| true),
                                        )
                                    } else {
                                        Some(
                                            crate::kernels_cuda::attn::mla::batched_matmul(
                                                run.ctx(),
                                                a_t,
                                                b_t,
                                                batch,
                                                bg.k,
                                                bg.n,
                                                bg.trans_b,
                                                &mut out_t,
                                            )
                                            .map(|()| true),
                                        )
                                    }
                                }
                                #[cfg(not(feature = "cuda"))]
                                {
                                    let _ = batch;
                                    None
                                }
                            }
                            BlasGemmKind::Fp8Block { gran: 128 } => {
                                #[cfg(feature = "cuda")]
                                {
                                    let atoms_ptr = fp8_scales_ptr?;
                                    Some(crate::kernels_cuda::linear::gemm::cublas_lt_fp8::matmul(
                                        run.ctx(),
                                        "blas_gemm",
                                        a_t,
                                        b_t.ptr,
                                        atoms_ptr,
                                        &mut out_t,
                                    ))
                                }
                                #[cfg(not(feature = "cuda"))]
                                {
                                    None
                                }
                            }
                            BlasGemmKind::Fp8Block { .. } => None,
                            BlasGemmKind::MxFp8 => {
                                #[cfg(feature = "cuda")]
                                {
                                    let atoms_ptr = fp8_scales_ptr?;
                                    Some(
                                        crate::kernels_cuda::linear::gemm::cublas_lt_fp8::matmul_mx(
                                            run.ctx(),
                                            "blas_gemm",
                                            a_t,
                                            b_t.ptr,
                                            atoms_ptr,
                                            &mut out_t,
                                        ),
                                    )
                                }
                                #[cfg(not(feature = "cuda"))]
                                {
                                    None
                                }
                            }
                        };
                        let res = if lane_shaped {
                            run.unseated(run_gemm)
                        } else {
                            run_gemm()
                        };
                        let Some(res) = res else {
                            return Ok(false);
                        };
                        match res {
                            Ok(true) => {}
                            Ok(false) => return Ok(false),
                            Err(e) => {
                                return Err(KernelError::Backend {
                                    op: "blas_gemm",
                                    detail: format!(
                                        "cuBLAS matmul failed for `{}`: {e}",
                                        spec.symbol
                                    ),
                                });
                            }
                        }
                    }
                    PassOp::MemsetZero(mz) => {
                        if mz.bytes > 0 {
                            let slots = self.slots.get(&call.symbol);
                            let base_ptr = if mz.slot == "SCRATCH" {
                                if scratch_override_ptr != 0 {
                                    scratch_override_ptr
                                } else {
                                    run.cover_scratch(cover_id).0
                                }
                            } else if mz.slot == "ZEROED_SCRATCH" {
                                if zeroed_override_ptr != 0 {
                                    zeroed_override_ptr
                                } else {
                                    self.zeroed_slabs.get(&spec_idx).map_or(0, Buffer::ptr)
                                }
                            } else {
                                find_out_slot(call, slots, &mz.slot)
                                    .or_else(|| find_in_slot(call, slots, &mz.slot))
                                    .filter(|&v| run.resolvable(v))
                                    .map_or(0, |v| run.tensor(v).ptr)
                            };
                            if base_ptr == 0 {
                                return Ok(false);
                            }
                            if crate::sizing::active() {
                                crate::kernels_cuda::sizing::counted();
                            } else {
                                let dst = base_ptr.wrapping_add(mz.offset) as *mut c_void;
                                let stream = run.ctx().stream();
                                // SAFETY: `dst..dst+mz.bytes` lies inside the resolved device
                                // scratch/tensor slab and `stream` is the active CUDA/HIP stream.
                                let res = unsafe {
                                    crate::device::ctx::check(
                                        "cudaMemsetAsync(poem)",
                                        crate::device::rt::cudaMemsetAsync(
                                            dst,
                                            0,
                                            mz.bytes as usize,
                                            stream.cast(),
                                        ),
                                    )
                                };
                                res.map_err(|e| KernelError::Backend {
                                    op: "poem_memset_zero",
                                    detail: format!(
                                        "memset_zero failed for `{}` ({}+{}, {}B): {e}",
                                        spec.symbol, mz.slot, mz.offset, mz.bytes
                                    ),
                                })?;
                            }
                        }
                    }
                }
            }
            Ok(true)
        }
        #[cfg(not(feature = "device"))]
        {
            let _ = (
                run,
                cover_id,
                spec_idx,
                spec,
                call,
                base_dir,
                plan,
                lane_shaped,
                stage_ptr,
                live_rows,
                bucket_rows,
                seq_kv_meta_ptr,
                step_plan_override,
                scratch_override_ptr,
                zeroed_override_ptr,
                meta,
            );
            Ok(false)
        }
    }

    #[cfg(feature = "device")]
    #[allow(clippy::too_many_arguments)]
    fn launch_one_pass(
        &self,
        run: &mut Run<'_>,
        cover_id: CoverId,
        spec_idx: usize,
        spec: &KernelSpec,
        call: &BoundCall,
        base_dir: &str,
        pass: &LaunchPass,
        lane_shaped: bool,
        stage_ptr: u64,
        live_rows: u32,
        bucket_rows: u32,
        step_plan_ptr: u64,
        seq_kv_meta_ptr: u64,
        scratch_override_ptr: u64,
        zeroed_override_ptr: u64,
        meta: PrimitiveMeta,
    ) -> std::result::Result<(), KernelError> {
        use crate::device::dr;
        use crate::device::graph::PatchParam;
        #[cfg(not(feature = "rocm"))]
        use crate::device::graph::PatchableKernelNode;

        // The size-only walk launches nothing, and an entry it deferred
        // (`begin_deferring`) has no function yet: it returns first. The
        // slabs a pass takes by name are sized here, as a built-in arm takes
        // them under the walk: the tickets scratch.
        if crate::sizing::active() {
            for arg in &pass.args {
                if let LaunchArg::Tickets { count } = arg {
                    tickets(run, *count)?;
                }
            }
            return Ok(());
        }
        let rel_path = join_kernel_source(base_dir, &pass.source);
        let mod_key = poem_module_key(&rel_path, pass.arch_accelerated);
        let stream = run.ctx().stream();
        let capturing = crate::device::alloc::is_capturing(stream);
        // A native pass (`launch(native = ...)`) has no module: its entry,
        // linked into the crate, launches its own kernels.
        // ROCm links no native entry: every one is refused as not in its build.
        #[cfg(not(feature = "rocm"))]
        let linked = crate::kernels_cuda::attn::native::entry;
        #[cfg(feature = "rocm")]
        let linked = |_: &str| None::<NativeEntry>;
        let native = match &pass.native {
            Some(name) => Some(linked(name).ok_or_else(|| KernelError::Backend {
                op: "poem_launch",
                detail: format!("native entry `{name}` is not in this build"),
            })?),
            None => None,
        };
        let func = if native.is_some() {
            core::ptr::null_mut()
        } else if let Some(loaded) = self.modules.get(&mod_key)
            && let Some(lf) = loaded.funcs.get(&pass.entry)
        {
            #[cfg(not(feature = "rocm"))]
            {
                let needed_smem = pass.max_dynamic_smem.max(pass.shared_mem_bytes);
                if needed_smem > 48 * 1024 {
                    lf.ensure_smem(&pass.entry, needed_smem, capturing)?;
                }
                if pass.cluster > 8 {
                    lf.ensure_wide_cluster(&pass.entry, capturing)?;
                }
            }
            lf.func
        } else if let Ok(guard) = self.dynamic_modules.lock()
            && let Some(lf) = guard
                .get(&(mod_key.clone(), pass.entry.clone()))
                .and_then(|loaded| loaded.funcs.get(&pass.entry))
        {
            #[cfg(not(feature = "rocm"))]
            {
                let needed_smem = pass.max_dynamic_smem.max(pass.shared_mem_bytes);
                if needed_smem > 48 * 1024 {
                    lf.ensure_smem(&pass.entry, needed_smem, capturing)?;
                }
                if pass.cluster > 8 {
                    lf.ensure_wide_cluster(&pass.entry, capturing)?;
                }
            }
            lf.func
        } else {
            return Err(KernelError::Backend {
                op: "poem_launch",
                detail: format!(
                    "entry `{}` not found in preloaded module `{rel_path}` (key `{mod_key}`)",
                    pass.entry
                ),
            });
        };

        let slots = self.slots.get(&call.symbol);
        let span = run.window().span();
        let offset_rows = if lane_shaped { 0 } else { span.row_offset };
        let (cover_scratch_ptr, _scratch_bytes) = run.cover_scratch(cover_id);
        let scratch_ptr = if scratch_override_ptr != 0 {
            scratch_override_ptr
        } else {
            cover_scratch_ptr
        };
        let zeroed_ptr = if zeroed_override_ptr != 0 {
            zeroed_override_ptr
        } else {
            self.zeroed_slabs.get(&spec_idx).map_or(0, Buffer::ptr)
        };

        let uses_device_window = stage_ptr != 0
            && pass
                .args
                .iter()
                .any(|a| matches!(a, LaunchArg::DeviceWindowPtr));
        let has_struct_arg = pass.args.iter().any(|a| {
            matches!(
                a,
                LaunchArg::StateRows { .. } | LaunchArg::TmaMap { .. } | LaunchArg::TmaNull
            )
        });
        let needs_patch = capturing
            && !lane_shaped
            && !uses_device_window
            && !has_struct_arg
            && pass.args.iter().any(LaunchArg::needs_graph_patch);

        let mut pack = ParamPack::with_capacity(pass.args.len());
        let mut patch_params: Vec<PatchParam> = if needs_patch {
            Vec::with_capacity(pass.args.len())
        } else {
            Vec::new()
        };

        for arg in &pass.args {
            let pparam = eval_launch_arg(
                arg,
                &mut pack,
                run,
                call,
                slots,
                lane_shaped,
                stage_ptr,
                offset_rows,
                live_rows,
                bucket_rows,
                scratch_ptr,
                zeroed_ptr,
                step_plan_ptr,
                seq_kv_meta_ptr,
                meta,
            )?;
            if needs_patch {
                patch_params.push(pparam);
            }
        }

        let mut ptrs = pack.as_ptrs();

        if let Some(entry) = native {
            // Its launches take the pointers as resolved here: a pass whose
            // pointers a captured graph patches per replay cannot be native.
            if needs_patch {
                return Err(KernelError::Backend {
                    op: "poem_launch",
                    detail: format!(
                        "native pass `{}` for `{}` takes a window-offset pointer",
                        pass.entry, spec.symbol
                    ),
                });
            }
            let count = u32::try_from(ptrs.len()).unwrap_or(u32::MAX);
            // SAFETY: `ptrs` points at `pack`'s values, both alive across the
            // call; the entry reads `count` of them and launches on `stream`.
            let code = unsafe { entry(ptrs.as_mut_ptr().cast(), count, stream.cast()) };
            if code != 0 {
                return Err(KernelError::Backend {
                    op: "poem_launch",
                    detail: format!(
                        "native `{}` for `{}` failed with CUDA error {code}",
                        pass.native.as_deref().unwrap_or(""),
                        spec.symbol
                    ),
                });
            }
            return Ok(());
        }

        #[cfg(not(feature = "rocm"))]
        let before_nodes = if needs_patch {
            crate::device::graph::capture_graph_nodes(stream).map(|(_, n)| n)
        } else {
            None
        };
        #[cfg(feature = "rocm")]
        let before_nodes: Option<Vec<*mut c_void>> = None;

        let grid = pass.grid;
        let block = pass.block;
        #[cfg(not(feature = "rocm"))]
        let code = {
            // SAFETY: `CUlaunchAttribute` is a C struct of an enum id whose zero is
            // `CU_LAUNCH_ATTRIBUTE_IGNORE` and a plain-data union; all-zero bytes are
            // a valid value. Only the first `num_attrs` entries reach the driver.
            let mut attrs: [dr::CUlaunchAttribute; 3] = unsafe { core::mem::zeroed() };
            let mut num_attrs = 0usize;
            if pass.cooperative {
                attrs[num_attrs].id = dr::CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_COOPERATIVE;
                attrs[num_attrs].value.cooperative = 1;
                num_attrs += 1;
            }
            if pass.cluster > 1 {
                attrs[num_attrs].id =
                    dr::CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
                attrs[num_attrs].value.clusterDim.x = pass.cluster;
                attrs[num_attrs].value.clusterDim.y = 1;
                attrs[num_attrs].value.clusterDim.z = 1;
                num_attrs += 1;
            }
            // A kernel that waits on its producer (`pdl_wait`) launches as a
            // programmatic dependent where the device allows it (`kernel.pdl`),
            // so it overlaps the producer's tail as the built-in arms do.
            let programmatic = pass.programmatic && run.ctx().tuning().pdl();
            if programmatic {
                attrs[num_attrs].id =
                    dr::CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
                attrs[num_attrs]
                    .value
                    .programmaticStreamSerializationAllowed = 1;
                num_attrs += 1;
            }
            let config = dr::CUlaunchConfig {
                gridDimX: grid[0].max(1),
                gridDimY: grid[1].max(1),
                gridDimZ: grid[2].max(1),
                blockDimX: block[0].max(1),
                blockDimY: block[1].max(1),
                blockDimZ: block[2].max(1),
                sharedMemBytes: pass.shared_mem_bytes,
                hStream: stream.cast(),
                attrs: if num_attrs > 0 {
                    attrs.as_mut_ptr()
                } else {
                    core::ptr::null_mut()
                },
                numAttrs: num_attrs as core::ffi::c_uint,
            };
            // SAFETY: `func` is owned by `self.modules` / `self.dynamic_modules` for the Shell
            // lifetime; `pack`, `ptrs`, and `attrs` outlive `cuLaunchKernelEx`.
            unsafe {
                dr::cuLaunchKernelEx(
                    &raw const config,
                    func,
                    ptrs.as_mut_ptr(),
                    core::ptr::null_mut(),
                )
            }
        };
        #[cfg(feature = "rocm")]
        let code = {
            // SAFETY: `func` is owned by `self.modules` / `self.dynamic_modules` for the Shell
            // lifetime; `pack` and `ptrs` outlive `cuLaunchKernel` (`hipModuleLaunchKernel`).
            unsafe {
                dr::cuLaunchKernel(
                    func,
                    grid[0].max(1),
                    grid[1].max(1),
                    grid[2].max(1),
                    block[0].max(1),
                    block[1].max(1),
                    block[2].max(1),
                    pass.shared_mem_bytes,
                    stream.cast(),
                    ptrs.as_mut_ptr(),
                    core::ptr::null_mut(),
                )
            }
        };
        if code != dr::CUresult::CUDA_SUCCESS {
            return Err(KernelError::Backend {
                op: "poem_launch",
                detail: format!(
                    "launch(`{}` for `{}`) failed with status {:?}",
                    pass.entry, spec.symbol, code
                ),
            });
        }

        #[cfg(not(feature = "rocm"))]
        if let Some(prev) = before_nodes
            && let Some((_, after)) = crate::device::graph::capture_graph_nodes(stream)
        {
            for node in after {
                if !prev.contains(&node) {
                    let mut nty = dr::CUgraphNodeType::CU_GRAPH_NODE_TYPE_EMPTY;
                    // SAFETY: `node` came from `cuGraphGetNodes` on the active capture graph.
                    let ok_ty = unsafe { dr::cuGraphNodeGetType(node, &raw mut nty) }
                        == dr::CUresult::CUDA_SUCCESS
                        && nty == dr::CUgraphNodeType::CU_GRAPH_NODE_TYPE_KERNEL;
                    if !ok_ty {
                        continue;
                    }
                    crate::device::graph::record_patchable_kernel_node(PatchableKernelNode {
                        node: node.cast(),
                        func: func.cast(),
                        grid_live_div: [0, 0, 0],
                        grid_fixed: grid,
                        block,
                        shared_mem_bytes: pass.shared_mem_bytes,
                        params: patch_params.clone(),
                    });
                    break;
                }
            }
        }
        #[cfg(feature = "rocm")]
        let _ = (before_nodes, patch_params);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_cuda_launch(
        &self,
        run: &mut Run<'_>,
        cover_id: CoverId,
        spec_idx: usize,
        spec: &KernelSpec,
        call: &BoundCall,
        g: &GenericLaunchSpec,
        rows: u32,
    ) -> std::result::Result<bool, KernelError> {
        #[cfg(all(feature = "cuda", not(feature = "rocm")))]
        {
            use crate::device::dr;
            use crate::device::graph::{PatchParam, PatchableKernelNode};

            let Some(loaded) = self.modules.get(&g.binary) else {
                return Err(KernelError::Backend {
                    op: "cuda_launch",
                    detail: format!("CUDA module `{}` was not loaded at load()", g.binary),
                });
            };
            if crate::sizing::active() {
                return Ok(true);
            }
            let slots = self.slots.get(&call.symbol);
            let stream = run.ctx().stream();
            let capturing = crate::device::alloc::is_capturing(stream);
            let lane_shaped = call
                .outs
                .iter()
                .flatten()
                .any(|&v| run.unwindowed_shaped(v));
            let stage_ptr = if lane_shaped {
                0
            } else {
                match run.ctx().stage() {
                    crate::kernels_cuda::ArgValue::Ptr(p) => p,
                    _ => 0,
                }
            };
            let span = run.window().span();
            let offset_rows = if lane_shaped { 0 } else { span.row_offset };
            let live_rows = if span.rows > 0 { span.rows } else { rows };
            let bucket_rows = run.ctx().pad().bucket.max(live_rows);
            let (scratch_ptr, _scratch_bytes) = run.cover_scratch(cover_id);
            let zeroed_ptr = self.zeroed_slabs.get(&spec_idx).map_or(0, Buffer::ptr);

            for pass in &g.passes {
                let Some(lf) = loaded.funcs.get(&pass.entry) else {
                    return Err(KernelError::Backend {
                        op: "cuda_launch",
                        detail: format!(
                            "entry `{}` not found in module `{}`",
                            pass.entry, g.binary
                        ),
                    });
                };
                let func = lf.func;

                let grid = pass.grid;
                let block = pass.block;
                let has_struct_arg = pass.args.iter().any(|a| {
                    matches!(
                        a,
                        LaunchArg::StateRows { .. } | LaunchArg::TmaMap { .. } | LaunchArg::TmaNull
                    )
                });
                let needs_patch = capturing
                    && !has_struct_arg
                    && pass.args.iter().any(LaunchArg::needs_graph_patch);

                let mut pack = ParamPack::with_capacity(pass.args.len());
                let mut patch_params: Vec<PatchParam> = if needs_patch {
                    Vec::with_capacity(pass.args.len())
                } else {
                    Vec::new()
                };

                for arg in &pass.args {
                    let pparam = eval_launch_arg(
                        arg,
                        &mut pack,
                        run,
                        call,
                        slots,
                        lane_shaped,
                        stage_ptr,
                        offset_rows,
                        live_rows,
                        bucket_rows,
                        scratch_ptr,
                        zeroed_ptr,
                        0,
                        0,
                        PrimitiveMeta::default(),
                    )?;
                    if needs_patch {
                        patch_params.push(pparam);
                    }
                }

                let mut ptrs = pack.as_ptrs();

                let before_nodes = if needs_patch {
                    crate::device::graph::capture_graph_nodes(stream).map(|(_, n)| n)
                } else {
                    None
                };

                let config = dr::CUlaunchConfig {
                    gridDimX: grid[0].max(1),
                    gridDimY: grid[1].max(1),
                    gridDimZ: grid[2].max(1),
                    blockDimX: block[0].max(1),
                    blockDimY: block[1].max(1),
                    blockDimZ: block[2].max(1),
                    sharedMemBytes: pass.shared_mem_bytes,
                    hStream: stream.cast(),
                    attrs: core::ptr::null_mut(),
                    numAttrs: 0,
                };
                // SAFETY: `func` is owned by `self.modules` for the entire Shell
                // lifetime; `arg_words` & `ptrs` outlive `cuLaunchKernelEx`.
                let code = unsafe {
                    dr::cuLaunchKernelEx(
                        &raw const config,
                        func,
                        ptrs.as_mut_ptr(),
                        core::ptr::null_mut(),
                    )
                };
                if code != dr::CUresult::CUDA_SUCCESS {
                    return Err(KernelError::Backend {
                        op: "cuda_launch",
                        detail: format!(
                            "cuLaunchKernelEx(`{}` for `{}`) failed with CUresult {:?}",
                            pass.entry, spec.symbol, code
                        ),
                    });
                }

                // Internal CUDA Graph Node Patching: capture the newly added
                // `CUgraphNode` handle so `GraphExec::patch_live` patches it
                // via `cuGraphExecKernelNodeSetParams_v2` before replay!
                if let Some(prev) = before_nodes
                    && let Some((_, after)) = crate::device::graph::capture_graph_nodes(stream)
                {
                    for node in after {
                        if !prev.contains(&node) {
                            let mut nty = dr::CUgraphNodeType::CU_GRAPH_NODE_TYPE_EMPTY;
                            // SAFETY: `node` was returned by `cuGraphGetNodes` on the active capture graph.
                            let ok_ty = unsafe { dr::cuGraphNodeGetType(node, &raw mut nty) }
                                == dr::CUresult::CUDA_SUCCESS
                                && nty == dr::CUgraphNodeType::CU_GRAPH_NODE_TYPE_KERNEL;
                            if !ok_ty {
                                continue;
                            }
                            crate::device::graph::record_patchable_kernel_node(
                                PatchableKernelNode {
                                    node: node.cast(),
                                    func: func.cast(),
                                    grid_live_div: [0, 0, 0],
                                    grid_fixed: grid,
                                    block,
                                    shared_mem_bytes: pass.shared_mem_bytes,
                                    params: patch_params.clone(),
                                },
                            );
                            break;
                        }
                    }
                }
            }
            Ok(true)
        }
        #[cfg(not(all(feature = "cuda", not(feature = "rocm"))))]
        {
            let _ = (run, cover_id, spec_idx, spec, call, g, rows);
            Ok(false)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_so_plugin(
        &self,
        run: &mut Run<'_>,
        cover_id: CoverId,
        spec_idx: usize,
        spec: &KernelSpec,
        call: &BoundCall,
        entry: &str,
        scratch: &poem_ir::ScratchSpec,
        rows: u32,
    ) -> std::result::Result<bool, KernelError> {
        let Some(plugin) = self.registry.get(entry) else {
            return Err(KernelError::Backend {
                op: "so_plugin",
                detail: format!("Layer-2 plugin `{entry}` is not registered"),
            });
        };
        let span = run.window().span();
        // `run.tensor(*vid)` below already slices every row-shaped tensor to
        // `span.row_offset..span.row_offset + span.rows` (while leaving weights
        // and lane-shaped tensors unshifted). Pass `row_offset = 0` so plugins
        // do not apply the window offset a second time!
        let row_offset = 0;
        let live_rows = if span.rows > 0 { span.rows } else { rows };
        let bucket_rows = run.ctx().pad().bucket.max(live_rows);

        let ins: Vec<PieTensorView> = call
            .ins
            .iter()
            .map(|slot| match slot {
                Some(vid) => tensor_to_view(run.tensor(*vid), false),
                None => PieTensorView::absent(),
            })
            .collect();
        let outs: Vec<PieTensorView> = call
            .outs
            .iter()
            .map(|slot| match slot {
                Some(vid) => tensor_to_view(run.tensor(*vid), true),
                None => PieTensorView::absent(),
            })
            .collect();
        let attrs = encode_attrs(&call.attrs);

        let (ephemeral_scratch_ptr, ephemeral_scratch_bytes) = run.cover_scratch(cover_id);
        let (zeroed_scratch_ptr, zeroed_scratch_bytes) = self
            .zeroed_slabs
            .get(&spec_idx)
            .map_or((0, 0), |b| (b.ptr(), b.bytes() as u64));

        let plan_key = scratch
            .shared_plan_key
            .as_deref()
            .or(spec.scratch.shared_plan_key.as_deref())
            .unwrap_or(entry);
        let (device_plan_ptr, device_plan_bytes) =
            self.step_plans.get(plan_key).map_or((0, 0), |s| {
                (
                    s.device.as_ref().map_or(0, Buffer::ptr),
                    s.device_bytes as u64,
                )
            });
        let user_handle = self
            .plan_states
            .get(&cover_id.0)
            .map_or(core::ptr::null_mut(), |p| p.ptr);

        let comm = PieCommView {
            nccl_comm: run.ctx().comm("so_plugin").unwrap_or(core::ptr::null_mut()),
            ..PieCommView::default()
        };
        let mut handles = self.build_handles(
            run.ctx().stream(),
            blas_handle(run.ctx(), "so_plugin"),
            &raw const comm,
        );
        // Borrow the live `crate::kernels_cuda::Ctx` (carrying `tuning`, `stage`, `pad`,
        // `cublas`, and device props) for the duration of this synchronous
        // `enqueue()` call so consolidated CUDA packs honor every profile knob
        // (e.g. `elemwise.rows_vec`, `pdl`) and staged CUDA Graph window.
        handles.device_props = core::ptr::from_ref(run.ctx()).cast();
        let device_window_ptr = if call
            .outs
            .iter()
            .flatten()
            .any(|&v| run.unwindowed_shaped(v))
        {
            0
        } else {
            match run.ctx().stage() {
                crate::kernels_cuda::ArgValue::Ptr(ptr) => ptr,
                _ => 0,
            }
        };
        let ctx = PieEnqueueCtx {
            user_handle,
            ins: ins.as_ptr(),
            n_ins: ins.len() as u32,
            n_outs: outs.len() as u32,
            outs: outs.as_ptr(),
            attrs: attrs.as_ptr(),
            n_attrs: attrs.len() as u32,
            bucket_rows,
            live_rows,
            row_offset,
            device_window_ptr,
            ephemeral_scratch_ptr,
            ephemeral_scratch_bytes,
            zeroed_scratch_ptr,
            zeroed_scratch_bytes,
            device_plan_ptr,
            device_plan_bytes,
            handles: &raw const handles,
        };

        // SAFETY: `ctx` points to live device tensor views, attrs, and engine handles.
        match unsafe { plugin.enqueue(&ctx) } {
            PieStatus::Ok => Ok(true),
            PieStatus::Declined => Ok(false),
            other => Err(KernelError::Backend {
                op: "so_plugin",
                detail: format!(
                    "Layer-2 plugin `{entry}` (`{}`) returned {other:?}",
                    spec.symbol
                ),
            }),
        }
    }
}

/// Capture-policing gate run at `load()` for `CaptureSafe` Layer-2 `.so`
/// plugins: captures one dry warmup call (`live_rows = 0`) under
/// `cudaStreamCaptureModeThreadLocal`. If the plugin calls `cudaMalloc`,
/// `cudaStreamSynchronize`, or any capture-illegal API inside `enqueue()`,
/// CUDA aborts the capture and `load()` refuses the plugin immediately.
///
/// Thread-local, not global: `enqueue()` runs on this thread, so its calls
/// are policed all the same, while a global capture would refuse every
/// other thread's synchronize for its length (`cudaErrorStreamCaptureUnsupported`,
/// 900), another model's load or fire on the device among them.
fn verify_plugin_capture_safety(
    device: &Context,
    meta: &DeviceMeta,
    plugin: &KernelPlugin,
    user_handle: *mut c_void,
    call: &BoundCall,
) -> Result<()> {
    #[cfg(all(feature = "cuda", not(feature = "rocm")))]
    {
        use crate::device::rt;
        let stream = device.stream();
        // SAFETY: `stream` is bound to this thread's context; capture is
        // begun and ended unconditionally within this function.
        unsafe {
            crate::device::ctx::check(
                "cudaStreamBeginCapture(CapturePolice)",
                rt::cudaStreamBeginCapture(
                    stream.cast(),
                    rt::cudaStreamCaptureMode::cudaStreamCaptureModeThreadLocal,
                ),
            )?;
        }

        let ins = vec![PieTensorView::absent(); call.ins.len()];
        let outs = vec![PieTensorView::absent(); call.outs.len()];
        let attrs = encode_attrs(&call.attrs);
        let comm = PieCommView::default();
        let handles = PieBackendHandles {
            backend_kind: PieBackendKind::Cuda as u32,
            device_ordinal: meta.ordinal,
            sm_arch: meta.sm_arch,
            num_sms: meta.sm_count,
            stream,
            cublaslt_handle: device
                .ctx()
                .cublas("capture_police")
                .unwrap_or(core::ptr::null_mut()),
            device_props: core::ptr::null(),
            comm_view: &raw const comm,
        };
        let ctx = PieEnqueueCtx {
            user_handle,
            ins: ins.as_ptr(),
            n_ins: ins.len() as u32,
            n_outs: outs.len() as u32,
            outs: outs.as_ptr(),
            attrs: attrs.as_ptr(),
            n_attrs: attrs.len() as u32,
            bucket_rows: 0,
            live_rows: 0,
            row_offset: 0,
            device_window_ptr: 0,
            ephemeral_scratch_ptr: 0,
            ephemeral_scratch_bytes: 0,
            zeroed_scratch_ptr: 0,
            zeroed_scratch_bytes: 0,
            device_plan_ptr: 0,
            device_plan_bytes: 0,
            handles: &raw const handles,
        };
        // SAFETY: dry capture-policing warmup on the bound stream.
        let status = unsafe { plugin.enqueue(&ctx) };

        let mut graph: rt::cudaGraph_t = core::ptr::null_mut();
        // SAFETY: ends the capture started above and destroys any resulting graph.
        let end_code = unsafe { rt::cudaStreamEndCapture(stream.cast(), &raw mut graph) };
        if !graph.is_null() {
            // SAFETY: `graph` is a non-null graph returned by `cudaStreamEndCapture`.
            unsafe {
                let _ = rt::cudaGraphDestroy(graph);
            }
        }
        if end_code != rt::cudaError::cudaSuccess {
            return Err(Fault::Unsupported(format!(
                "capture-policing gate REJECTED plugin `{}`: illegal stream-capture operation \
                 (e.g. cudaMalloc or host sync) inside enqueue() (cudaStreamEndCapture={end_code:?})",
                plugin.name()
            )));
        }
        if matches!(
            status,
            PieStatus::Panic | PieStatus::InvalidArg | PieStatus::DeviceError
        ) {
            return Err(Fault::Unsupported(format!(
                "capture-policing gate REJECTED plugin `{}`: warmup returned {status:?}",
                plugin.name()
            )));
        }
        Ok(())
    }
    #[cfg(not(all(feature = "cuda", not(feature = "rocm"))))]
    {
        let _ = (device, meta, plugin, user_handle, call);
        Ok(())
    }
}

/// Public entry point to Poem's load-time Layer-2 plugin capture-policing gate
/// (`verify_plugin_capture_safety`, `cudaStreamCaptureModeThreadLocal`) using a real
/// statically linked `PieKernelVtable`.
pub fn audit_plugin_capture_safety(
    device: &Context,
    vtable: pie_kernel_abi::PieKernelVtable,
) -> Result<()> {
    let plugin = KernelPlugin::from_static(vtable)
        .map_err(|e| Fault::Unsupported(format!("plugin ABI validation rejected vtable: {e}")))?;
    let dev_props = device.device();
    let sm_major = dev_props.cc_major;
    let sm_minor = 0u32;
    let meta = DeviceMeta {
        ordinal: device.ordinal(),
        sm_count: dev_props.num_sm,
        sm_arch: sm_major * 10 + sm_minor,
        sm_major,
        sm_minor,
        max_smem: dev_props.max_smem_per_sm,
        max_smem_optin: dev_props.max_smem_per_block_optin,
        launch_ns: None,
        cached_gbps: None,
        rows_vec: true,
        tcgen05: false,
        warp_block_scale: false,
        max_cluster: 1,
    };
    let call = BoundCall {
        symbol: plugin.name().to_owned(),
        alt: 0,
        ins: Box::new([None]),
        outs: Box::new([None]),
        attrs: Box::new([]),
    };
    verify_plugin_capture_safety(device, &meta, &plugin, core::ptr::null_mut(), &call)
}

/// Runs a `PieKernelVtable`'s `enqueue` callback once OUTSIDE CUDA Graph capture
/// on a dry context (measuring whether a naive non-captured unit test passes).
pub fn audit_plugin_non_captured_enqueue(
    device: &Context,
    vtable: pie_kernel_abi::PieKernelVtable,
) -> Result<bool> {
    let plugin = KernelPlugin::from_static(vtable)
        .map_err(|e| Fault::Unsupported(format!("plugin ABI validation rejected vtable: {e}")))?;
    let comm = PieCommView::default();
    let dev_props = device.device();
    let handles = PieBackendHandles {
        backend_kind: PieBackendKind::Cuda as u32,
        device_ordinal: device.ordinal(),
        sm_arch: dev_props.cc_major * 10,
        num_sms: dev_props.num_sm,
        stream: device.stream(),
        cublaslt_handle: core::ptr::null_mut(),
        device_props: core::ptr::null(),
        comm_view: &raw const comm,
    };
    let ctx = PieEnqueueCtx {
        user_handle: core::ptr::null_mut(),
        ins: core::ptr::null(),
        n_ins: 0,
        n_outs: 0,
        outs: core::ptr::null(),
        attrs: core::ptr::null(),
        n_attrs: 0,
        bucket_rows: 16,
        live_rows: 16,
        row_offset: 0,
        device_window_ptr: 0,
        ephemeral_scratch_ptr: 0,
        ephemeral_scratch_bytes: 0,
        zeroed_scratch_ptr: 0,
        zeroed_scratch_bytes: 0,
        device_plan_ptr: 0,
        device_plan_bytes: 0,
        handles: &raw const handles,
    };
    // SAFETY: `ctx`, `ins`, `outs`, `attrs`, and `handles` remain valid on the
    // stack for the duration of the synchronous `enqueue` vtable call.
    let rc = unsafe { (plugin.vtable().enqueue)(&ctx) };
    let _ = device.synchronize();
    Ok(rc == PieStatus::Ok as i32)
}

fn select_arm(kimpl: &KernelImpl, rows: u32) -> &KernelImpl {
    match kimpl {
        KernelImpl::ByBucketRows(arms) => {
            for arm in arms {
                match arm.max_rows {
                    Some(hi) if rows <= hi => return select_arm(&arm.impl_, rows),
                    None => return select_arm(&arm.impl_, rows),
                    _ => {}
                }
            }
            &KernelImpl::Builtin
        }
        other => other,
    }
}

fn map_dtype(dt: Dtype) -> PieDtype {
    match dt {
        Dtype::Bf16 => PieDtype::Bf16,
        Dtype::F16 => PieDtype::F16,
        Dtype::F32 => PieDtype::F32,
        Dtype::I32 => PieDtype::I32,
        Dtype::U32 => PieDtype::U32,
        Dtype::I64 | Dtype::U64 => PieDtype::I64,
        Dtype::U8 | Dtype::I8 => PieDtype::U8,
        Dtype::E4m3 => PieDtype::Fp8E4m3,
        Dtype::E5m2 => PieDtype::Fp8E5m2,
        Dtype::U4g64 => PieDtype::U4g64,
        Dtype::Mxfp4 | Dtype::E2m1 => PieDtype::Mxfp4,
        Dtype::Nvfp4 => PieDtype::Nvfp4,
        Dtype::Bool => PieDtype::Bool,
        _ => PieDtype::Unknown,
    }
}

fn tensor_to_view(t: crate::kernels_cuda::Tensor, mutable: bool) -> PieTensorView {
    let mut flags = PIE_TENSOR_FLAG_CONTIGUOUS;
    if mutable {
        flags |= PIE_TENSOR_FLAG_MUTABLE;
    }
    PieTensorView {
        ptr: t.ptr,
        aux_ptr: 0,
        aux2_ptr: 0,
        rows: t.rows,
        cols: t.width,
        stride_rows: u64::from(t.width),
        dtype: map_dtype(t.dtype) as u32,
        flags,
    }
}

fn encode_attrs(attrs: &[BoundAttr]) -> Vec<PieAttr> {
    attrs
        .iter()
        .map(|a| match a {
            BoundAttr::None => PieAttr::none(),
            BoundAttr::Bool(b) => PieAttr::from_bool(*b),
            BoundAttr::U32(v) => PieAttr::from_u32(*v),
            BoundAttr::I32(v) => PieAttr::from_i32(*v),
            BoundAttr::F32(v) => PieAttr::from_f32(*v),
            BoundAttr::Str(s) => PieAttr::from_str_parts(s.as_ptr().cast(), s.len() as u32),
        })
        .collect()
}

/// The kernel library's headers, for a `.poem` CUDA source that includes
/// one of them (a manifest launching a library kernel such as
/// `elemwise/norm.cu`'s `rmsnorm_runs`); none for a source that includes
/// only the shim, so its unit (and its cache key) stays as it was.
#[cfg(all(any(feature = "device", test), feature = "cuda", not(feature = "rocm")))]
fn library_headers_for(source: &str) -> Vec<(&'static str, &'static str)> {
    use crate::kernels_cuda::source::LIBRARY;
    let includes_library = source.lines().any(|line| {
        line.trim_start()
            .strip_prefix("#include")
            .and_then(|rest| rest.trim().strip_prefix('"'))
            .and_then(|rest| rest.split('"').next())
            .is_some_and(|name| LIBRARY.iter().any(|header| header.name == name))
    });
    if includes_library {
        // Headers only: the library also lists every kernel source, and its
        // `include/` files (under both spellings) are already the shim's.
        LIBRARY
            .iter()
            .filter(|header| {
                (header.name.ends_with(".cuh") || header.name.ends_with(".h"))
                    && !header.name.starts_with("include/")
                    && !LIBRARY
                        .iter()
                        .any(|other| other.name.strip_prefix("include/") == Some(header.name))
            })
            .map(|header| (header.name, header.text))
            .collect()
    } else {
        Vec::new()
    }
}

#[cfg(feature = "device")]
fn dev_snapshot(meta: &DeviceMeta) -> poem::star::pattern::DevSnapshot {
    poem::star::pattern::DevSnapshot {
        target: crate::KERNEL_TARGET.to_owned(),
        sm_major: meta.sm_major,
        sm_minor: meta.sm_minor,
        sm_count: meta.sm_count,
        max_smem: meta.max_smem,
        max_smem_optin: meta.max_smem_optin,
        ipc_p2p: false,
        launch_ns: meta.launch_ns,
        cached_gbps: meta.cached_gbps,
        rows_vec: meta.rows_vec,
        tcgen05: meta.tcgen05,
        warp_block_scale: meta.warp_block_scale,
        max_cluster: meta.max_cluster.max(1),
        ..Default::default()
    }
}

#[cfg(feature = "device")]
fn shape_cols(shape: &[poem_ir::Dim]) -> u32 {
    if shape.is_empty() {
        return 0;
    }
    if matches!(shape[0], poem_ir::Dim::Const(_)) {
        match shape.last() {
            Some(poem_ir::Dim::Const(c)) => u32::try_from(*c).unwrap_or(0),
            _ => 0,
        }
    } else {
        let prod: u64 = shape[1..]
            .iter()
            .filter_map(|d| match d {
                poem_ir::Dim::Const(c) => Some(*c),
                _ => None,
            })
            .product();
        u32::try_from(prod).unwrap_or(0)
    }
}

#[cfg(feature = "device")]
fn shape_rows(shape: &[poem_ir::Dim], bucket_rows: u32) -> u32 {
    match shape.first() {
        Some(poem_ir::Dim::Const(c)) => u32::try_from(*c).unwrap_or(0),
        Some(poem_ir::Dim::TokensTimes(k)) => bucket_rows.saturating_mul((*k).max(1)),
        Some(_) => bucket_rows,
        None => 0,
    }
}

#[cfg(feature = "device")]
pub(crate) fn build_call_snapshot_from_trace(
    trace: &Trace,
    call: &BoundCall,
    slots: Option<&SlotNames>,
    bucket_rows: u32,
) -> poem::star::pattern::CallSnapshot {
    let fan = call
        .outs
        .iter()
        .flatten()
        .next()
        .and_then(|v| trace.values.get(v.0 as usize))
        .and_then(|decl| match &decl.ty {
            poem_ir::Ty::Tensor { shape, .. } => match shape.first() {
                Some(poem_ir::Dim::TokensTimes(k)) => Some((*k).max(1)),
                _ => None,
            },
            _ => None,
        })
        .unwrap_or(1);
    let mut snap = poem::star::pattern::CallSnapshot {
        symbol: call.symbol.clone(),
        alt: u32::from(call.alt),
        bucket_rows: bucket_rows.max(1),
        fan,
        ..Default::default()
    };
    for (idx, opt_vid) in call.ins.iter().enumerate() {
        let Some(vid) = opt_vid else {
            continue;
        };
        let name = slots
            .and_then(|s| s.ins.get(idx))
            .cloned()
            .unwrap_or_else(|| idx.to_string());
        if let Some(decl) = trace.values.get(vid.0 as usize)
            && let poem_ir::Ty::Tensor { dtype, shape } = &decl.ty
        {
            let w = shape_cols(shape);
            let r = shape_rows(shape, snap.bucket_rows);
            snap.dtypes.insert(name.clone(), *dtype);
            snap.rows.insert(name.clone(), r);
            snap.cols.insert(name.clone(), w);
            snap.strides.insert(name.clone(), w);
            if matches!(dtype, dtype::Dtype::Mxfp4 | dtype::Dtype::Nvfp4) {
                snap.attrs
                    .insert(format!("{name}_planes_ok"), BoundAttr::Bool(true));
                snap.attrs
                    .insert(format!("{name}_scales_dtype"), BoundAttr::Str("u8".into()));
                snap.attrs.insert(
                    format!("{name}_has_aux1"),
                    BoundAttr::Bool(*dtype == dtype::Dtype::Nvfp4),
                );
                snap.attrs
                    .insert(format!("{name}_scale_atoms"), BoundAttr::Bool(false));
                snap.attrs
                    .insert(format!("{name}_streamed"), BoundAttr::Bool(false));
                snap.attrs
                    .insert(format!("{name}_tabled"), BoundAttr::Bool(false));
                snap.attrs
                    .insert(format!("{name}_has_hits"), BoundAttr::Bool(false));
                snap.attrs
                    .insert(format!("{name}_host"), BoundAttr::Bool(false));
                snap.attrs
                    .insert(format!("{name}_has_bf16_copy"), BoundAttr::Bool(false));
                snap.attrs
                    .insert(format!("{name}_has_fp8_copy"), BoundAttr::Bool(false));
            }
        } else {
            if let Some(decl) = trace.values.get(vid.0 as usize)
                && let poem_ir::Def::Cache(c) = decl.def
                && let Some(poem_ir::CacheRow::Kv { dtype, .. }) = trace.caches.get(c as usize)
            {
                snap.attrs.insert("kv_page_size".into(), BoundAttr::U32(16));
                snap.attrs
                    .insert("kv_layout_hnd".into(), BoundAttr::Bool(false));
                snap.attrs.insert(
                    "kv_fp8".into(),
                    BoundAttr::Bool(*dtype == dtype::Dtype::E4m3),
                );
                snap.attrs.insert(
                    "kv_bf16".into(),
                    BoundAttr::Bool(*dtype == dtype::Dtype::Bf16),
                );
                snap.attrs
                    .insert("kv_has_envelopes".into(), BoundAttr::Bool(false));
                snap.attrs
                    .insert("kv_page_stride_elems".into(), BoundAttr::U32(0));
                snap.attrs.insert("kv_cells".into(), BoundAttr::U32(0));
                snap.attrs.insert("kv_seq_stride".into(), BoundAttr::U32(0));
                snap.attrs
                    .insert("kv_head_stride".into(), BoundAttr::U32(0));
                snap.attrs.insert("kv_packed".into(), BoundAttr::Bool(true));
                snap.attrs.insert("kv_live_k".into(), BoundAttr::U32(0));
                snap.attrs.insert("kv_live_v".into(), BoundAttr::U32(0));
                snap.attrs
                    .insert("kv_page_stride_k_elems".into(), BoundAttr::U32(0));
                snap.attrs
                    .insert("kv_page_stride_v_elems".into(), BoundAttr::U32(0));
                snap.attrs
                    .insert("kv_scheme_byte".into(), BoundAttr::I32(0));
                snap.attrs.insert("kv_block_size".into(), BoundAttr::I32(0));
                snap.attrs
                    .insert("kv_max_pages_per_request".into(), BoundAttr::U32(0));
                snap.attrs.insert("kv_keys_width".into(), BoundAttr::U32(0));
                snap.attrs.insert(
                    "kv_values_dtype".into(),
                    BoundAttr::Str(format!("{dtype:?}").to_lowercase()),
                );
            }
            snap.cols.entry(name).or_insert(0);
        }
    }
    for (idx, opt_vid) in call.outs.iter().enumerate() {
        let Some(vid) = opt_vid else {
            continue;
        };
        let name = slots
            .and_then(|s| s.outs.get(idx))
            .cloned()
            .unwrap_or_else(|| format!("out{idx}"));
        if let Some(decl) = trace.values.get(vid.0 as usize)
            && let poem_ir::Ty::Tensor { dtype, shape } = &decl.ty
        {
            let w = shape_cols(shape);
            let r = shape_rows(shape, snap.bucket_rows);
            snap.dtypes.entry(name.clone()).or_insert(*dtype);
            snap.rows.entry(name.clone()).or_insert(r);
            snap.cols.entry(name.clone()).or_insert(w);
            snap.strides.entry(name).or_insert(w);
        } else {
            snap.cols.entry(name).or_insert(0);
        }
    }
    for (idx, val) in call.attrs.iter().enumerate() {
        let name = slots
            .and_then(|s| s.attrs.get(idx))
            .cloned()
            .unwrap_or_else(|| idx.to_string());
        snap.attrs.insert(name, val.clone());
    }
    snap
}

#[cfg(feature = "device")]
fn populate_tuning_snapshot(
    t: &crate::kernels_cuda::tuning::Tuning,
    out: &mut HashMap<String, BoundAttr>,
) {
    #[cfg(not(feature = "rocm"))]
    {
        for (k, v) in [
            ("pdl", t.pdl),
            ("rows_vec", t.rows_vec),
            ("hc_tile", t.hc_tile),
            ("hc_mma", t.hc_mma),
            ("ssm_conv_vec4", t.ssm_conv_vec4),
            ("ssm_gdn_fused_scan", t.ssm_gdn_fused_scan),
            ("ssm_gdn_tc5", t.ssm_gdn_tc5),
            ("ssm_gdn_out_bf16", t.ssm_gdn_out_bf16),
            ("ssm_kda_chunked", t.ssm_kda_chunked),
            ("ssm_kda_step_fused", t.ssm_kda_step_fused),
            ("gemv_narrow", t.gemv_narrow),
            ("gemm_fp8_shadow", t.gemm_fp8_shadow),
            ("gemm_fp8_mx", t.gemm_fp8_mx),
            ("fp8_o_down", t.fp8_o_down),
            ("moe_tc5", t.moe_tc5),
            ("mxfp4_grouped", t.mxfp4_grouped),
            ("mxfp4_wmma", t.mxfp4_wmma),
            ("mxfp4_cvt", t.mxfp4_cvt),
            ("mxfp4_select_lean", t.mxfp4_select_lean),
            ("prefill_tc5", t.prefill_tc5),
            ("prefill_sm90", t.prefill_sm90),
            (
                "prefill_fa3",
                t.prefill_fa3 && native_entry_linked("fa3_prefill_hd256"),
            ),
            ("prefill_wide_sliding", t.prefill_wide_sliding),
            ("decode_gqa", t.decode_gqa),
            ("decode_gqa_deep_64", t.decode_gqa_deep_64),
            ("merge_warp", t.merge_warp),
            ("mla_naive", t.mla_naive),
            ("mla_sparse", t.mla_sparse),
            ("mla_wgmma", t.mla_wgmma),
            ("mla_dense_short", t.mla_dense_short),
            ("norm_emit", t.norm_emit),
            ("attn_res_fused_norm", t.attn_res_fused_norm),
            ("fa2_live", t.fa2_live),
            ("selected_mma", t.selected_mma),
            ("index_mma", t.index_mma),
            ("index_tc5", t.index_tc5),
            ("index_fp4_tc5", t.index_fp4_tc5),
            ("index_radix", t.index_radix),
            ("pool_mma", t.pool_mma),
            ("compressed_replay", t.compressed_replay),
            ("grouped_gemv", t.grouped_gemv),
            ("affine_mma", t.affine_mma),
            ("affine_grouped", t.affine_grouped),
            ("affine_wmma", t.affine_wmma),
        ] {
            out.insert(k.to_owned(), BoundAttr::Bool(v));
        }
        for (k, v) in [
            ("hc_mega_from", t.hc_mega_from),
            ("hc_mega_until", t.hc_mega_until),
            ("ssm_gdn_scan_until", t.ssm_gdn_scan_until),
            ("ssm_gdn_step_blocks", t.ssm_gdn_step_blocks),
            ("gemv_splitk_max_n", t.gemv_splitk_max_n),
            ("gemm_rows_m", t.gemm_rows_m),
            ("gemm_skinny_rows", t.gemm_skinny_rows),
            ("gemm_narrow_n", t.gemm_narrow_n),
            ("gemm_bf16_split_from", t.gemm_bf16_split_from),
            ("gemm_tc5_raster", t.gemm_tc5_raster),
            ("gemm_fp8_gemv_until", t.gemm_fp8_gemv_until),
            ("gemm_fp8_wide_from", t.gemm_fp8_wide_from),
            ("gemm_fp8_mma_gemv_until", t.gemm_fp8_mma_gemv_until),
            ("gemm_fp8_mma_k_until", t.gemm_fp8_mma_k_until),
            ("gemm_fp8_grouped_tc5_until", t.gemm_fp8_grouped_tc5_until),
            ("qmm_gemm_from", t.qmm_gemm_from),
            ("qmm_gemv_mma_from", t.qmm_gemv_mma_from),
            ("qmm_long_rows", t.qmm_long_rows),
            ("qmm_split_warps_per_sm", t.qmm_split_warps_per_sm),
            ("qmm_split_thin_max", t.qmm_split_thin_max),
            ("qmm_split_wide_max", t.qmm_split_wide_max),
            ("moe_tc5_from", t.moe_tc5_from),
            ("mxfp4_mma_from", t.mxfp4_mma_from),
            ("mxfp4_mma_until", t.mxfp4_mma_until),
            ("mxfp4_mma_per_from", t.mxfp4_mma_per_from),
            ("mxfp4_staged_from", t.mxfp4_staged_from),
            ("mxfp4_staged_narrow_until", t.mxfp4_staged_narrow_until),
            ("mxfp4_run_until", t.mxfp4_run_until),
            ("mxfp4_cvt_ksplit_until", t.mxfp4_cvt_ksplit_until),
            ("mxfp4_bf16_from", t.mxfp4_bf16_from),
            ("mxfp4_fp8_from", t.mxfp4_fp8_from),
            ("mxfp4_w4a8_from", t.mxfp4_w4a8_from),
            ("mxfp4_grouped_reuse", t.mxfp4_grouped_reuse),
            ("nvfp4_mma_from", t.nvfp4_mma_from),
            ("nvfp4_mma_until", t.nvfp4_mma_until),
            ("nvfp4_wide_from", t.nvfp4_wide_from),
            ("nvfp4_w4a4_from", t.nvfp4_w4a4_from),
            ("moe_mega_until", t.moe_mega_until),
            ("moe_mega_bf16_from", t.moe_mega_bf16_from),
            ("gate_tc5_until", t.gate_tc5_until),
            ("qkv_rows_from", t.qkv_rows_from),
            ("prefill_ctas_per_sm", t.prefill_ctas_per_sm),
            ("decode_gqa_min_group", t.decode_gqa_min_group),
            ("decode_gqa_from_64", t.decode_gqa_from_64),
            ("decode_gqa_whole_window", t.decode_gqa_whole_window),
            ("decode_gqa_cluster", t.decode_gqa_cluster),
            ("mla_expanded_from", t.mla_expanded_from),
            ("mla_wgmma_rows", t.mla_wgmma_rows),
            ("prefill_sm90_rows", t.prefill_sm90_rows),
            ("selected_cluster", t.selected_cluster),
            ("index_split_until", t.index_split_until),
            ("compressed_decode_until", t.compressed_decode_until),
            ("compressed_prefill_from", t.compressed_prefill_from),
            ("compressed_fp4_pass_from", t.compressed_fp4_pass_from),
            ("affine_grouped_from", t.affine_grouped_from),
        ] {
            out.insert(k.to_owned(), BoundAttr::U32(v));
        }
    }
    #[cfg(feature = "rocm")]
    {
        for (k, v) in [
            ("moe_grouped", t.moe_grouped),
            ("moe_lt_grouped", t.moe_lt_grouped),
            ("mxfp4_grouped", t.mxfp4_grouped),
            ("mxfp4_wmma", t.mxfp4_wmma),
            ("affine_grouped", t.affine_grouped),
            ("affine_wmma", t.affine_wmma),
            ("moe_batch", t.moe_batch),
        ] {
            out.insert(k.to_owned(), BoundAttr::Bool(v));
        }
        for (k, v) in [
            ("decode_chunk_floor_tokens", t.decode_chunk_floor_tokens),
            ("gemv_splitk_max_n", t.gemv_splitk_max_n),
            ("qmm_gemm_from", t.qmm_gemm_from),
            ("qmm_long_rows", t.qmm_long_rows),
            ("qmm_split_warps_per_sm", t.qmm_split_warps_per_sm),
            ("qmm_split_thin_max", t.qmm_split_thin_max),
            ("qmm_split_wide_max", t.qmm_split_wide_max),
            ("prefill_ctas_per_sm", t.prefill_ctas_per_sm),
            ("gemm_skinny_rows", t.gemm_skinny_rows),
            ("gemm_skinny_quad_from", t.gemm_skinny_quad_from),
            ("gemm_skinny_dense_rows", t.gemm_skinny_dense_rows),
            ("gemm_skinny_batch_min_n", t.gemm_skinny_batch_min_n),
            ("gemm_turn_from", t.gemm_turn_from),
            ("gemm_turn_until", t.gemm_turn_until),
            ("gemm_turn_wide_until", t.gemm_turn_wide_until),
            ("moe_group_at", t.moe_group_at),
            ("moe_lt_mlp_from", t.moe_lt_mlp_from),
            ("moe_ordered_from", t.moe_ordered_from),
            ("mxfp4_grouped_reuse", t.mxfp4_grouped_reuse),
            ("affine_grouped_from", t.affine_grouped_from),
            ("moe_batch_from", t.moe_batch_from),
            ("moe_batch_until", t.moe_batch_until),
            ("moe_dense_batch_until", t.moe_dense_batch_until),
            ("moe_dense_wide_from", t.moe_dense_wide_from),
            ("dense_batch_from", t.dense_batch_from),
            ("dense_batch_until", t.dense_batch_until),
            ("mla_absorb_q_until", t.mla_absorb_q_until),
            ("mla_absorb_out_from", t.mla_absorb_out_from),
            ("mla_absorb_out_until", t.mla_absorb_out_until),
            ("fp8_decode_until", t.fp8_decode_until),
            ("fp8_narrow_until", t.fp8_narrow_until),
            ("ssm_gdn_wide_from", t.ssm_gdn_wide_from),
            ("gemm_live_from", t.gemm_live_from),
        ] {
            out.insert(k.to_owned(), BoundAttr::U32(v));
        }
    }
}

#[cfg(feature = "device")]
fn build_call_snapshot_from_run(
    run: &Run<'_>,
    call: &BoundCall,
    slots: Option<&SlotNames>,
    bucket_rows: u32,
    fan: u32,
) -> poem::star::pattern::CallSnapshot {
    let mut snap = poem::star::pattern::CallSnapshot {
        symbol: call.symbol.clone(),
        alt: u32::from(call.alt),
        bucket_rows: bucket_rows.max(1),
        fan: fan.max(1),
        ..Default::default()
    };
    populate_tuning_snapshot(&run.ctx().tuning(), &mut snap.tuning);
    for (idx, opt_vid) in call.ins.iter().enumerate() {
        let Some(vid) = opt_vid else {
            continue;
        };
        let name = slots
            .and_then(|s| s.ins.get(idx))
            .cloned()
            .unwrap_or_else(|| idx.to_string());
        if run.resolvable(*vid) {
            let t = run.tensor(*vid);
            // 1D checkpoint weights (`weight([D])`) are represented by `backend-cuda`
            // as `Tensor { rows: D, width: 1 }` (whereas row-major activations have
            // `width = cols`). Normalize 1D weights so `call.cols("weight")` returns `D`.
            let (rows, cols, backing) = if run.is_weight(*vid) && t.width == 1 && t.rows > 1 {
                (1, t.rows, 1)
            } else {
                (t.rows, t.width, run.backing_rows(*vid))
            };
            snap.dtypes.insert(name.clone(), t.dtype);
            snap.rows.insert(name.clone(), rows);
            snap.backing_rows.insert(name.clone(), backing);
            snap.cols.insert(name.clone(), cols);
            snap.strides.insert(name, cols);
        } else if let Some((dt, rows, cols)) = run.weight_plane_meta(*vid) {
            snap.dtypes.insert(name.clone(), dt);
            snap.rows.insert(name.clone(), rows);
            snap.cols.insert(name.clone(), cols);
            snap.strides.insert(name.clone(), cols);
            if let Some((repacked, atoms, lanes, scales_dt, has_aux1, is_host)) =
                run.weight_plane_flags(*vid)
            {
                let tbl = run.bank_table(*vid);
                snap.attrs.insert(
                    format!("{name}_planes_ok"),
                    BoundAttr::Bool(!repacked && !lanes),
                );
                snap.attrs.insert(
                    format!("{name}_scales_dtype"),
                    BoundAttr::Str(format!("{scales_dt:?}").to_lowercase()),
                );
                snap.attrs
                    .insert(format!("{name}_has_aux1"), BoundAttr::Bool(has_aux1));
                snap.attrs
                    .insert(format!("{name}_scale_atoms"), BoundAttr::Bool(atoms));
                snap.attrs
                    .insert(format!("{name}_streamed"), BoundAttr::Bool(tbl.streams()));
                snap.attrs
                    .insert(format!("{name}_tabled"), BoundAttr::Bool(tbl.tabled()));
                snap.attrs
                    .insert(format!("{name}_has_hits"), BoundAttr::Bool(tbl.hits != 0));
                snap.attrs
                    .insert(format!("{name}_host"), BoundAttr::Bool(is_host));
                #[cfg(feature = "cuda")]
                {
                    snap.attrs.insert(
                        format!("{name}_has_bf16_copy"),
                        BoundAttr::Bool(run.mxfp4_bf16_bank(*vid).is_some()),
                    );
                    snap.attrs.insert(
                        format!("{name}_has_fp8_copy"),
                        BoundAttr::Bool(run.mxfp4_fp8_bank(*vid).is_some()),
                    );
                }
            }
        } else {
            if let Some((_, pool)) = run.kv_table_and_pool(*vid) {
                #[allow(clippy::useless_conversion)]
                let stride = crate::kernels_cuda::attn::kv::shared_page_elems("poem_kv", &pool)
                    .ok()
                    .and_then(|s| u32::try_from(s).ok())
                    .unwrap_or(0);
                let k_bpe = pool.keys.dtype.bits().div_ceil(8).max(1);
                let v_bpe = pool.values.dtype.bits().div_ceil(8).max(1);
                let k_stride_elems = u32::try_from(pool.page_stride[0] / k_bpe).unwrap_or(0);
                let v_stride_elems = u32::try_from(pool.page_stride[1] / v_bpe).unwrap_or(0);
                let kv_pairs: [(&str, BoundAttr); 19] = [
                    ("kv_page_size", BoundAttr::U32(pool.page_size.max(1) as u32)),
                    ("kv_layout_hnd", BoundAttr::Bool(pool.layout != 0)),
                    (
                        "kv_fp8",
                        BoundAttr::Bool(crate::kernels_cuda::attn::kv::native_e4m3(&pool)),
                    ),
                    (
                        "kv_bf16",
                        BoundAttr::Bool(crate::kernels_cuda::attn::kv::native_bf16(&pool)),
                    ),
                    ("kv_has_envelopes", BoundAttr::Bool(pool.has_envelopes)),
                    ("kv_page_stride_elems", BoundAttr::U32(stride)),
                    ("kv_cells", BoundAttr::U32(pool.keys.rows)),
                    (
                        "kv_seq_stride",
                        BoundAttr::U32(u32::try_from(pool.seq_stride.max(0)).unwrap_or(0)),
                    ),
                    (
                        "kv_head_stride",
                        BoundAttr::U32(u32::try_from(pool.head_stride.max(0)).unwrap_or(0)),
                    ),
                    ("kv_packed", BoundAttr::Bool(pool.packed())),
                    ("kv_live_k", BoundAttr::U32(pool.live[0])),
                    ("kv_live_v", BoundAttr::U32(pool.live[1])),
                    ("kv_page_stride_k_elems", BoundAttr::U32(k_stride_elems)),
                    ("kv_page_stride_v_elems", BoundAttr::U32(v_stride_elems)),
                    ("kv_scheme_byte", BoundAttr::I32(pool.scheme_byte)),
                    ("kv_block_size", BoundAttr::I32(pool.block_size)),
                    (
                        "kv_max_pages_per_request",
                        BoundAttr::U32(pool.max_pages_per_request.max(0) as u32),
                    ),
                    ("kv_keys_width", BoundAttr::U32(pool.keys.width)),
                    (
                        "kv_keys_dtype",
                        BoundAttr::Str(format!("{:?}", pool.keys.dtype).to_lowercase()),
                    ),
                ];
                let values_dt = BoundAttr::Str(format!("{:?}", pool.values.dtype).to_lowercase());
                for (k, v) in kv_pairs {
                    // Always record per-slot `{slot}_kv_*` so dual-KV ops
                    // (`fused.pool_attention`) never overwrite `cache` with `entries`.
                    snap.attrs.insert(format!("{name}_{k}"), v.clone());
                    // Flat `kv_*` keeps first-writer (primary `cache`) semantics.
                    snap.attrs.entry(k.into()).or_insert(v);
                }
                snap.attrs
                    .insert(format!("{name}_kv_values_dtype"), values_dt.clone());
                snap.attrs
                    .entry("kv_values_dtype".into())
                    .or_insert(values_dt);
                snap.attrs
                    .entry("fire_lanes".into())
                    .or_insert(BoundAttr::U32(run.fire_lanes().max(1)));
            }
            if let Some((dt, cols)) = run.value_dtype_and_cols(*vid) {
                snap.dtypes.entry(name.clone()).or_insert(dt);
                snap.rows.entry(name.clone()).or_insert(bucket_rows);
                snap.cols.entry(name.clone()).or_insert(cols);
                snap.strides.entry(name).or_insert(cols);
            } else {
                snap.cols.entry(name).or_insert(0);
            }
        }
    }
    for (idx, opt_vid) in call.outs.iter().enumerate() {
        let Some(vid) = opt_vid else {
            continue;
        };
        let name = slots
            .and_then(|s| s.outs.get(idx))
            .cloned()
            .unwrap_or_else(|| format!("out{idx}"));
        if run.resolvable(*vid) {
            let t = run.tensor(*vid);
            snap.dtypes.entry(name.clone()).or_insert(t.dtype);
            snap.rows.entry(name.clone()).or_insert(t.rows);
            snap.backing_rows
                .entry(name.clone())
                .or_insert_with(|| run.backing_rows(*vid));
            snap.cols.entry(name.clone()).or_insert(t.width);
            snap.strides.entry(name).or_insert(t.width);
        } else if let Some((dt, cols)) = run.value_dtype_and_cols(*vid) {
            snap.dtypes.entry(name.clone()).or_insert(dt);
            snap.rows.entry(name.clone()).or_insert(bucket_rows);
            snap.cols.entry(name.clone()).or_insert(cols);
            snap.strides.entry(name).or_insert(cols);
        } else {
            snap.cols.entry(name).or_insert(0);
        }
    }
    for (idx, val) in call.attrs.iter().enumerate() {
        let name = slots
            .and_then(|s| s.attrs.get(idx))
            .cloned()
            .unwrap_or_else(|| idx.to_string());
        snap.attrs.insert(name, val.clone());
    }
    snap
}

fn join_kernel_source(base_dir: &str, source: &str) -> String {
    let rooted = matches!(
        source.split('/').next(),
        Some("cuda" | "rocm" | "metal" | "vulkan" | "wgpu" | "cerebras" | "xla")
    );
    let joined = if rooted || source.starts_with('/') || base_dir.is_empty() {
        source.to_owned()
    } else {
        format!("{}/{source}", base_dir.trim_end_matches('/'))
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

/// Resolves a Tier-1 `PoemConfigure` kernel (`file`, `entry`, `block`) from the
/// compiled `kernels/{cuda,rocm}/**/*.poem` manifest rather than hardcoding
/// kernel paths at call sites, memoized by `op`.
pub(crate) fn resolve_manifest_fire(
    op: &'static str,
    lanes: u32,
    lane_offset: u32,
    context: u32,
) -> std::result::Result<crate::kernels_cuda::jit::Fire, crate::kernels_cuda::error::Error> {
    use crate::kernels_cuda::jit::{Fire, Launch, kernel, refuse};
    use std::sync::{LazyLock, Mutex};

    type ManifestEntry = (&'static str, &'static str, [u32; 3]);
    type ManifestCache = HashMap<&'static str, ManifestEntry>;
    static CACHE: LazyLock<Mutex<ManifestCache>> = LazyLock::new(|| Mutex::new(HashMap::new()));

    if let Some(&(file, entry, block)) = CACHE
        .lock()
        .expect("cuda manifest cache lock poisoned")
        .get(op)
    {
        return Ok(Fire::at(kernel(file, entry)).apply(Launch::grid([lanes, 1, 1], block)));
    }

    let spec = crate::specs()
        .iter()
        .find(|s| s.symbol == op)
        .ok_or_else(|| {
            refuse(
                op,
                format!(
                    "manifest entry `{op}` not found for `{}`",
                    crate::KERNEL_TARGET
                ),
            )
        })?;
    let KernelImpl::PoemConfigure(cfg) = &spec.impl_ else {
        return Err(refuse(
            op,
            format!("manifest entry `{op}` is not a Tier-1 PoemConfigure kernel"),
        ));
    };
    let mut call = poem::star::pattern::CallSnapshot {
        symbol: op.to_owned(),
        bucket_rows: lanes.max(1),
        ..Default::default()
    };
    call.attrs
        .insert("lane_offset".to_owned(), BoundAttr::U32(lane_offset));
    call.attrs
        .insert("context".to_owned(), BoundAttr::U32(context.max(1)));
    let dev = poem::star::pattern::DevSnapshot {
        target: crate::KERNEL_TARGET.to_owned(),
        ..Default::default()
    };
    let plan = poem::star::pattern::eval_configure_variants(cfg, &call, &dev)
        .map_err(|e| refuse(op, format!("manifest configure() failed for `{op}`: {e}")))?
        .ok_or_else(|| refuse(op, format!("no matching manifest variant for `{op}`")))?;
    let Some(poem_ir::PassOp::Launch(pass)) = plan.passes.first() else {
        return Err(refuse(
            op,
            format!("manifest plan for `{op}` produced no launch pass"),
        ));
    };
    let full = join_kernel_source(&cfg.base_dir, &pass.source);
    let prefix = format!("{}/", crate::KERNEL_TARGET);
    let unit_rel = full.strip_prefix(&prefix).unwrap_or(&full);
    let file: &'static str = Box::leak(unit_rel.to_owned().into_boxed_str());
    let entry: &'static str = Box::leak(pass.entry.clone().into_boxed_str());
    let block = pass.block;
    CACHE
        .lock()
        .expect("cuda manifest cache lock poisoned")
        .insert(op, (file, entry, block));
    Ok(Fire::at(kernel(file, entry)).apply(Launch::grid([lanes, 1, 1], block)))
}

#[cfg(feature = "device")]
/// A `.poem` HIP unit (`rel_path`'s `entry_names`) compiled for `arch`, from
/// the code-object cache or hiprtc, logged as `jit::cache` logs its units.
/// The cache also keeps a unit's refusal (a code object that asks HIP for
/// scratch): a later boot declines it without compiling it again. The key
/// moves with the unit's text, the carried headers, the entries, the
/// architecture and hiprtc's version.
#[cfg(all(feature = "device", feature = "rocm"))]
fn rocm_poem_unit(
    rel_path: &str,
    source_text: String,
    arch: &str,
    entry_names: &[String],
) -> Result<(Vec<u8>, HashMap<String, String>)> {
    use crate::kernels_cuda::source;
    let started = std::time::Instant::now();
    let rtc = crate::kernels_cuda::jit::hiprtc::version()
        .map_err(|e| Fault::Unsupported(format!("hiprtc version for `{rel_path}`: {e}")))?;
    let key = format!(
        "poem/{rel_path}/{arch}/r{:016x}/h{:016x}/i{:016x}/rtc{rtc}",
        source::fnv1a64(source_text.as_bytes()),
        source::digest(source::LIBRARY),
        source::fnv1a64(entry_names.join("\n").as_bytes()),
    );
    let path = crate::kernels_cuda::disk::dir(crate::kernels_cuda::disk::CODE_OBJECTS)
        .map(|d| d.join(format!("{:016x}.poem", source::fnv1a64(key.as_bytes()))));
    let done = |compiled: bool, verdict: &str| {
        tracing::info!(
            unit = rel_path,
            entries = ?entry_names,
            arch,
            compiled,
            verdict,
            ms = started.elapsed().as_secs_f64() * 1e3,
            "resolved a poem device unit"
        );
    };
    if let Some(cached) = path
        .as_ref()
        .and_then(|p| std::fs::read(p).ok())
        .and_then(|b| poem_unit_decode(&key, &b))
    {
        return match cached {
            PoemUnit::Image(image, lowered) => {
                done(false, "ok");
                Ok((image, entry_names.iter().cloned().zip(lowered).collect()))
            }
            PoemUnit::Refused(why) => {
                done(false, "refused (cached)");
                Err(Fault::Unsupported(why))
            }
        };
    }
    let built =
        crate::kernels_cuda::jit::hiprtc::compile_text(&crate::kernels_cuda::jit::hiprtc::Job {
            name: "poem_hip",
            source: source_text,
            arch,
            headers: source::LIBRARY,
            wanted: entry_names,
        })
        .map_err(|e| Fault::Unsupported(format!("hiprtc compile error for `{rel_path}`: {e}")))?;
    let unit = match crate::kernels_cuda::hip::code_object::refuse_late_buffers(&built.code) {
        Ok(()) => PoemUnit::Image(built.code, built.lowered),
        Err(why) => PoemUnit::Refused(why),
    };
    if let Some(path) = &path {
        poem_unit_write(path, &poem_unit_encode(&key, &unit));
    }
    match unit {
        PoemUnit::Image(image, lowered) => {
            done(true, "ok");
            Ok((image, entry_names.iter().cloned().zip(lowered).collect()))
        }
        PoemUnit::Refused(why) => {
            done(true, "refused");
            Err(Fault::Unsupported(why))
        }
    }
}

#[cfg(all(feature = "device", feature = "rocm"))]
enum PoemUnit {
    Image(Vec<u8>, Vec<String>),
    Refused(String),
}

/// `key`, then a tag (0 an image with its lowered names, 1 a refusal with its
/// reason), then the body, then the FNV-1a hash of all of it.
#[cfg(all(feature = "device", feature = "rocm"))]
fn poem_unit_encode(key: &str, unit: &PoemUnit) -> Vec<u8> {
    fn put(out: &mut Vec<u8>, bytes: &[u8]) {
        out.extend_from_slice(&u32::try_from(bytes.len()).unwrap_or(u32::MAX).to_le_bytes());
        out.extend_from_slice(bytes);
    }
    let mut out = Vec::new();
    put(&mut out, key.as_bytes());
    match unit {
        PoemUnit::Image(image, lowered) => {
            out.push(0);
            out.extend_from_slice(
                &u32::try_from(lowered.len())
                    .unwrap_or(u32::MAX)
                    .to_le_bytes(),
            );
            for name in lowered {
                put(&mut out, name.as_bytes());
            }
            put(&mut out, image);
        }
        PoemUnit::Refused(why) => {
            out.push(1);
            put(&mut out, why.as_bytes());
        }
    }
    let sum = crate::kernels_cuda::source::fnv1a64(&out);
    out.extend_from_slice(&sum.to_le_bytes());
    out
}

/// A cache file's unit, if it is whole and under `key`; anything else is a
/// miss, and the compile overwrites it.
#[cfg(all(feature = "device", feature = "rocm"))]
fn poem_unit_decode(key: &str, bytes: &[u8]) -> Option<PoemUnit> {
    fn take(bytes: &[u8]) -> Option<(&[u8], &[u8])> {
        let (len, rest) = bytes.split_at_checked(4)?;
        rest.split_at_checked(u32::from_le_bytes(len.try_into().ok()?) as usize)
    }
    let (body, sum) = bytes.split_at_checked(bytes.len().checked_sub(8)?)?;
    if u64::from_le_bytes(sum.try_into().ok()?) != crate::kernels_cuda::source::fnv1a64(body) {
        return None;
    }
    let (stored, rest) = take(body)?;
    if stored != key.as_bytes() {
        return None;
    }
    let (&tag, mut rest) = rest.split_first()?;
    match tag {
        0 => {
            let (count, tail) = rest.split_at_checked(4)?;
            rest = tail;
            let mut lowered = Vec::new();
            for _ in 0..u32::from_le_bytes(count.try_into().ok()?) {
                let (name, tail) = take(rest)?;
                lowered.push(std::str::from_utf8(name).ok()?.to_owned());
                rest = tail;
            }
            let (image, tail) = take(rest)?;
            (tail.is_empty() && !image.is_empty()).then(|| PoemUnit::Image(image.to_vec(), lowered))
        }
        1 => {
            let (why, tail) = take(rest)?;
            let why = std::str::from_utf8(why).ok()?;
            tail.is_empty().then(|| PoemUnit::Refused(why.to_owned()))
        }
        _ => None,
    }
}

#[cfg(all(test, feature = "device", feature = "rocm"))]
mod poem_unit_cache_tests {
    use super::{PoemUnit, poem_unit_decode, poem_unit_encode};

    #[test]
    fn a_poem_unit_round_trips_and_a_damaged_or_foreign_one_is_a_miss() {
        let image = PoemUnit::Image(vec![1, 2, 3], vec!["_Z1a".into(), "_Z1b".into()]);
        let bytes = poem_unit_encode("k", &image);
        assert!(matches!(
            poem_unit_decode("k", &bytes),
            Some(PoemUnit::Image(i, l)) if i == [1, 2, 3] && l == ["_Z1a", "_Z1b"]
        ));
        assert!(poem_unit_decode("other", &bytes).is_none());
        let mut torn = bytes.clone();
        torn[6] ^= 1;
        assert!(poem_unit_decode("k", &torn).is_none());
        let refused = poem_unit_encode(
            "k",
            &PoemUnit::Refused("asks the HIP runtime for scratch".into()),
        );
        assert!(matches!(
            poem_unit_decode("k", &refused),
            Some(PoemUnit::Refused(why)) if why.contains("scratch")
        ));
    }
}

#[cfg(all(feature = "device", feature = "rocm"))]
fn poem_unit_write(path: &std::path::Path, bytes: &[u8]) {
    let Some(parent) = path.parent() else { return };
    if std::fs::create_dir_all(parent).is_err() {
        return;
    }
    let staging = path.with_extension(format!("poem.{}", std::process::id()));
    if std::fs::write(&staging, bytes).is_ok() && std::fs::rename(&staging, path).is_err() {
        let _ = std::fs::remove_file(&staging);
    }
}

#[cfg(feature = "device")]
fn poem_module_key(rel_path: &str, arch_accelerated: bool) -> String {
    format!("poem:{rel_path}:accel={arch_accelerated}")
}

#[cfg(feature = "device")]
fn resolve_cuda_source_text(rel_path: &str, allow_overlays: bool) -> Result<String> {
    if allow_overlays
        && let Some(overlay_src) = poem_compiler::kernels::read_user_kernel_source(rel_path)
    {
        return Ok(overlay_src);
    }
    if let Some(embedded) = poem_compiler::kernels::builtin_kernel_source(rel_path) {
        return Ok(embedded.to_owned());
    }
    let stripped = rel_path
        .strip_prefix("cuda/")
        .or_else(|| rel_path.strip_prefix("rocm/"))
        .unwrap_or(rel_path);
    if let Some(lib_src) = crate::kernels_cuda::source::text_of(stripped) {
        return Ok(lib_src.to_owned());
    }
    let direct = Path::new(rel_path);
    if direct.is_file() {
        return std::fs::read_to_string(direct).map_err(|e| {
            Fault::Unsupported(format!("failed to read CUDA source `{rel_path}`: {e}"))
        });
    }
    Err(Fault::Unsupported(format!(
        "CUDA kernel source `{rel_path}` not found in built-in catalog or configured kernels_dir"
    )))
}

#[cfg(feature = "device")]
fn find_in_slot(call: &BoundCall, slots: Option<&SlotNames>, name: &str) -> Option<ValueId> {
    if let Ok(idx) = name.parse::<usize>() {
        return call.opt_in(idx);
    }
    let idx = slots?.ins.iter().position(|s| s == name)?;
    call.opt_in(idx)
}

#[cfg(feature = "device")]
fn find_out_slot(call: &BoundCall, slots: Option<&SlotNames>, name: &str) -> Option<ValueId> {
    if let Ok(idx) = name.parse::<usize>() {
        return call.opt_out(idx);
    }
    let idx = slots?.outs.iter().position(|s| s == name)?;
    call.opt_out(idx)
}

#[cfg(feature = "device")]
fn find_any_slot(call: &BoundCall, slots: Option<&SlotNames>, name: &str) -> Option<ValueId> {
    find_in_slot(call, slots, name).or_else(|| find_out_slot(call, slots, name))
}

#[cfg(feature = "device")]
fn find_attr<'a>(
    call: &'a BoundCall,
    slots: Option<&SlotNames>,
    name: &str,
) -> Option<&'a BoundAttr> {
    if let Ok(idx) = name.parse::<usize>() {
        return call.attrs.get(idx);
    }
    let idx = slots?.attrs.iter().position(|s| s == name)?;
    call.attrs.get(idx)
}

#[cfg(feature = "device")]
fn upload_seq_kv_meta(
    slot: &mut SeqKvMetaSlot,
    meta: &crate::layout_abi::PieSeqKvMeta,
    stream: *mut c_void,
) -> Result<()> {
    let bytes = core::mem::size_of::<crate::layout_abi::PieSeqKvMeta>();
    // SAFETY: `slot.host` was allocated with `Pinned::mapped(bytes)` and `meta` is `#[repr(C)]`.
    unsafe {
        core::ptr::copy_nonoverlapping(
            (meta as *const crate::layout_abi::PieSeqKvMeta).cast::<u8>(),
            slot.host.host(),
            bytes,
        );
        crate::device::ctx::check(
            "cudaMemcpyAsync(seq_kv_meta)",
            crate::device::rt::cudaMemcpyAsync(
                slot.device.ptr() as *mut c_void,
                slot.host.host().cast(),
                bytes,
                crate::device::rt::cudaMemcpyKind::cudaMemcpyHostToDevice,
                stream.cast(),
            ),
        )?;
    }
    Ok(())
}

#[cfg(feature = "rocm")]
fn pass_requires_cuda_only(pass: &LaunchPass) -> bool {
    pass.cluster > 1
        || pass.cooperative
        || pass
            .args
            .iter()
            .any(|a| matches!(a, LaunchArg::TmaMap { .. } | LaunchArg::TmaNull))
}

#[cfg(feature = "rocm")]
fn plan_requires_cuda_only(plan: &ConcreteLaunchPlan) -> bool {
    plan.step_prepare
        .as_ref()
        .is_some_and(|sp| pass_requires_cuda_only(&sp.pass))
        || plan.passes.iter().any(|op| match op {
            PassOp::Launch(p) => pass_requires_cuda_only(p),
            PassOp::BlasGemm(_) | PassOp::MemsetZero(_) => false,
        })
}

/// A native pass's entry: it reads `count` launch pointers and launches
/// its own kernels on `stream` (`kernels_cuda::attn::native::Entry`).
#[cfg(feature = "rocm")]
type NativeEntry = unsafe extern "C" fn(
    params: *mut *mut core::ffi::c_void,
    count: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// Whether this build links the native entry `name` (`launch(native = ...)`).
#[cfg(feature = "device")]
fn native_entry_linked(name: &str) -> bool {
    #[cfg(feature = "cuda")]
    {
        crate::kernels_cuda::attn::native::entry(name).is_some()
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = name;
        false
    }
}

#[cfg(feature = "device")]
struct FnvHasher(u64);

#[cfg(feature = "device")]
impl core::hash::Hasher for FnvHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
}

#[cfg(feature = "device")]
fn hash_primitive_call(
    run: &Run<'_>,
    call: &BoundCall,
    kv_cache: Option<ValueId>,
    kv_slab: Option<(u64, u64, u64, i64)>,
) -> u64 {
    use core::hash::{Hash, Hasher};
    let mut h = FnvHasher(0xcbf2_9ce4_8422_2325);
    call.alt.hash(&mut h);
    call.ins.len().hash(&mut h);
    for opt_vid in call.ins.iter() {
        match opt_vid {
            None => 0u8.hash(&mut h),
            Some(vid) => {
                1u8.hash(&mut h);
                if run.resolvable(*vid) {
                    let t = run.tensor(*vid);
                    let (rows, cols, backing) = if run.is_weight(*vid) && t.width == 1 && t.rows > 1
                    {
                        (1, t.rows, 1)
                    } else {
                        (t.rows, t.width, run.backing_rows(*vid))
                    };
                    t.dtype.hash(&mut h);
                    rows.hash(&mut h);
                    backing.hash(&mut h);
                    cols.hash(&mut h);
                } else if let Some((dt, rows, cols)) = run.weight_plane_meta(*vid) {
                    dt.hash(&mut h);
                    rows.hash(&mut h);
                    cols.hash(&mut h);
                } else {
                    if let Some((_, pool)) = run.kv_table_and_pool(*vid) {
                        pool.page_size.hash(&mut h);
                        pool.layout.hash(&mut h);
                        pool.keys.rows.hash(&mut h);
                        pool.seq_stride.hash(&mut h);
                        pool.head_stride.hash(&mut h);
                        pool.scheme_byte.hash(&mut h);
                        pool.block_size.hash(&mut h);
                        pool.packed().hash(&mut h);
                        pool.keys.dtype.hash(&mut h);
                        pool.keys.width.hash(&mut h);
                    }
                    if let Some((dt, cols)) = run.value_dtype_and_cols(*vid) {
                        dt.hash(&mut h);
                        cols.hash(&mut h);
                    }
                }
            }
        }
    }
    call.outs.len().hash(&mut h);
    for opt_vid in call.outs.iter() {
        match opt_vid {
            None => 0u8.hash(&mut h),
            Some(vid) => {
                1u8.hash(&mut h);
                if run.resolvable(*vid) {
                    let t = run.tensor(*vid);
                    t.dtype.hash(&mut h);
                    t.rows.hash(&mut h);
                    run.backing_rows(*vid).hash(&mut h);
                    t.width.hash(&mut h);
                } else if let Some((dt, cols)) = run.value_dtype_and_cols(*vid) {
                    dt.hash(&mut h);
                    cols.hash(&mut h);
                }
            }
        }
    }
    call.attrs.len().hash(&mut h);
    for attr in call.attrs.iter() {
        match attr {
            BoundAttr::None => 0u8.hash(&mut h),
            BoundAttr::Bool(b) => {
                1u8.hash(&mut h);
                b.hash(&mut h);
            }
            BoundAttr::U32(v) => {
                2u8.hash(&mut h);
                v.hash(&mut h);
            }
            BoundAttr::I32(v) => {
                3u8.hash(&mut h);
                v.hash(&mut h);
            }
            BoundAttr::F32(v) => {
                4u8.hash(&mut h);
                v.to_bits().hash(&mut h);
            }
            BoundAttr::Str(s) => {
                5u8.hash(&mut h);
                s.hash(&mut h);
            }
        }
    }
    if let Some(cache) = kv_cache
        && let Some((_, pool)) = run.kv_table_and_pool(cache)
    {
        #[allow(clippy::useless_conversion)]
        let stride = crate::kernels_cuda::attn::kv::shared_page_elems("poem_kv", &pool)
            .ok()
            .and_then(|s| u32::try_from(s).ok())
            .unwrap_or(0);
        pool.page_size.hash(&mut h);
        pool.layout.hash(&mut h);
        crate::kernels_cuda::attn::kv::native_e4m3(&pool).hash(&mut h);
        crate::kernels_cuda::attn::kv::native_bf16(&pool).hash(&mut h);
        pool.has_envelopes.hash(&mut h);
        stride.hash(&mut h);
        pool.keys.rows.hash(&mut h);
        pool.seq_stride.hash(&mut h);
        pool.head_stride.hash(&mut h);
        pool.live.hash(&mut h);
        pool.scheme_byte.hash(&mut h);
        pool.packed().hash(&mut h);
        pool.page_stride.hash(&mut h);
        pool.keys.dtype.hash(&mut h);
        pool.keys.width.hash(&mut h);
        pool.values.dtype.hash(&mut h);
    }
    if let Some((_, _, _, stride)) = kv_slab {
        1u8.hash(&mut h);
        stride.hash(&mut h);
    }
    h.finish()
}

#[cfg(all(feature = "cuda", not(feature = "rocm")))]
#[allow(clippy::too_many_arguments)]
fn resolve_tma_base_ptr(
    run: &Run<'_>,
    call: &BoundCall,
    slots: Option<&SlotNames>,
    slot: &str,
    plane: u8,
    scratch_ptr: u64,
    zeroed_ptr: u64,
    meta: PrimitiveMeta,
) -> u64 {
    if slot == "SCRATCH" {
        return scratch_ptr;
    }
    if slot == "ZEROED_SCRATCH" {
        return zeroed_ptr;
    }
    let Some(vid) = find_any_slot(call, slots, slot).or_else(|| {
        if slot == "cache" || slot == "kv" {
            meta.kv_cache
        } else {
            None
        }
    }) else {
        return 0;
    };
    if let Some((codes, scales, biases)) = run.maybe_planes(vid) {
        return match plane {
            0 => codes.ptr,
            1 => scales.ptr,
            2 => biases.map_or(0, |b| b.ptr),
            _ => 0,
        };
    }
    if let Some((_, pool)) = resolve_kv_pool(run, vid, meta.kv_pool_mode) {
        return match plane {
            0 => pool.keys.ptr,
            1 => pool.values.ptr,
            2 => pool.key_scales.ptr,
            3 => pool.value_scales.ptr,
            _ => 0,
        };
    }
    if plane == 0 {
        if run.resolvable(vid) {
            run.tensor(vid).ptr
        } else {
            run.weight_codes_ptr(vid)
        }
    } else {
        run.weight_aux_ptr(vid, plane - 1)
    }
}

#[cfg(all(feature = "cuda", not(feature = "rocm")))]
#[allow(clippy::too_many_arguments)]
fn resolve_tma_map_target(
    run: &Run<'_>,
    call: &BoundCall,
    slots: Option<&SlotNames>,
    slot: &str,
    plane: u8,
    dims: [u32; 3],
    strides: [u64; 2],
    byte_offset: u64,
    from_expert_window: bool,
    scratch_ptr: u64,
    zeroed_ptr: u64,
    meta: PrimitiveMeta,
) -> Option<(u64, [u32; 3])> {
    let mut eff_dims = dims;
    let base = if from_expert_window
        && let Some(vid) = find_any_slot(call, slots, slot).or(meta.expert_bank)
        && let tbl = run.bank_table(vid)
        && tbl.tabled()
        && tbl.window.0 != 0
        && tbl.window.1 > 0
    {
        if eff_dims[2] == 0 || strides[1] < strides[0] {
            if strides[0] == 0 {
                return None;
            }
            let rows = u32::try_from(tbl.window.1 / strides[0]).ok()?;
            if rows == 0 || i32::try_from(rows).is_err() {
                return None;
            }
            eff_dims[1] = rows;
        } else {
            if strides[1] == 0 {
                return None;
            }
            let slices = u32::try_from(tbl.window.1 / strides[1]).ok()?;
            if slices == 0 || i32::try_from(slices).is_err() {
                return None;
            }
            eff_dims[2] = slices;
        }
        tbl.window.0
    } else {
        resolve_tma_base_ptr(run, call, slots, slot, plane, scratch_ptr, zeroed_ptr, meta)
    };
    if base == 0 {
        return None;
    }
    let ptr = base.checked_add(byte_offset)?;
    if !ptr.is_multiple_of(16) {
        return None;
    }
    Some((ptr, eff_dims))
}

#[cfg(all(feature = "cuda", not(feature = "rocm")))]
fn encode_tma_map(
    ptr: u64,
    dims: [u32; 3],
    box_dims: [u32; 3],
    strides: [u64; 2],
    dtype: Dtype,
    swizzle: u8,
    tma_fmt: u8,
) -> std::result::Result<[u64; 16], KernelError> {
    use crate::device::dr;
    use crate::kernels_cuda::linear::gemm_sm100;
    if ptr == 0 || !ptr.is_multiple_of(16) {
        return Err(KernelError::Backend {
            op: "poem_tma_map",
            detail: format!("TMA base pointer {ptr:#x} must be non-null and 16-byte aligned"),
        });
    }
    let ty = if tma_fmt == 1 {
        dr::CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B
    } else {
        match dtype {
            Dtype::Bf16 => dr::CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
            Dtype::F16 => dr::CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_FLOAT16,
            Dtype::F32 => dr::CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
            Dtype::U8
            | Dtype::I8
            | Dtype::E4m3
            | Dtype::E5m2
            | Dtype::E8m0
            | Dtype::Mxfp4
            | Dtype::Nvfp4
            | Dtype::E2m1 => dr::CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_UINT8,
            Dtype::U32 | Dtype::I32 | Dtype::U4g64 => {
                dr::CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_UINT32
            }
            Dtype::U64 | Dtype::I64 => dr::CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_UINT64,
            other => {
                return Err(KernelError::Backend {
                    op: "poem_tma_map",
                    detail: format!("unsupported TMA dtype `{other:?}`"),
                });
            }
        }
    };
    let sw = match swizzle {
        0 => dr::CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_NONE,
        1 | 32 => dr::CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_32B,
        2 | 64 => dr::CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_64B,
        3 | 128 => dr::CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B,
        other => {
            return Err(KernelError::Backend {
                op: "poem_tma_map",
                detail: format!("unsupported TMA swizzle `{other}`"),
            });
        }
    };
    gemm_sm100::encode(gemm_sm100::Map {
        ptr,
        ty,
        dims,
        strides,
        boxes: box_dims,
        swizzle: sw,
    })
    .map_err(|e| KernelError::Backend {
        op: "poem_tma_map",
        detail: format!("TMA map encode failed: {e}"),
    })
}

#[cfg(feature = "device")]
fn resolve_kv_pool(
    run: &Run<'_>,
    vid: ValueId,
    mode: KvPoolMode,
) -> Option<(u32, crate::kernels_cuda::KvPool)> {
    let (table, auto_pool) = run.kv_table_and_pool(vid)?;
    match mode {
        KvPoolMode::Auto => Some((table, auto_pool)),
        KvPoolMode::Windowed => Some((table, run.pool(vid))),
        KvPoolMode::Whole => run.pool_whole(vid).map(|p| (table, p)),
    }
}

/// Whether any pass of `plan` writes a recurrent pool's rows (`RS_WRITE`).
#[cfg(feature = "device")]
fn plan_writes_rs(plan: &ConcreteLaunchPlan) -> bool {
    plan.passes.iter().any(|op| {
        matches!(op, PassOp::Launch(pass)
            if pass.args.iter().any(|arg| matches!(arg, LaunchArg::RsWrite { .. })))
    })
}

/// Whether an `RS_WRITE` launch takes this fire's recurrent rows: a step
/// window (a row a lane), no extended rows, and no value of the call
/// buffered (a lane carrying rows past its commit, which the carried
/// kernels take). Anything else falls through to the cover's children.
#[cfg(feature = "device")]
fn rs_write_takes(run: &Run<'_>, call: &BoundCall) -> bool {
    rs_takes(
        run.is_step_window(),
        run.rs_extended(),
        call.ins
            .iter()
            .chain(call.outs.iter())
            .flatten()
            .any(|&v| run.rs_buffered(v)),
    )
}

#[cfg(feature = "device")]
const fn rs_takes(step_window: bool, extended: bool, buffered: bool) -> bool {
    step_window && !extended && !buffered
}

#[cfg(all(test, feature = "rocm"))]
pub(crate) const fn rs_takes_for_test(step_window: bool, extended: bool, buffered: bool) -> bool {
    rs_takes(step_window, extended, buffered)
}

/// `TICKETS(count)`: the context's device tickets scratch.
#[cfg(feature = "device")]
fn tickets(run: &Run<'_>, count: u32) -> std::result::Result<u64, KernelError> {
    #[cfg(feature = "rocm")]
    {
        run.ctx()
            .tickets("poem.tickets", count)
            .map_err(crate::error::kernel)
    }
    #[cfg(not(feature = "rocm"))]
    {
        let _ = (run, count);
        Err(KernelError::Backend {
            op: "poem.tickets",
            detail: "TICKETS is not served on CUDA".to_owned(),
        })
    }
}

#[cfg(feature = "device")]
#[allow(clippy::too_many_arguments)]
fn eval_launch_arg(
    arg: &LaunchArg,
    pack: &mut ParamPack,
    run: &Run<'_>,
    call: &BoundCall,
    slots: Option<&SlotNames>,
    lane_shaped: bool,
    stage_ptr: u64,
    offset_rows: u32,
    live_rows: u32,
    bucket_rows: u32,
    scratch_ptr: u64,
    zeroed_ptr: u64,
    step_plan_ptr: u64,
    seq_kv_meta_ptr: u64,
    meta: PrimitiveMeta,
) -> std::result::Result<crate::device::graph::PatchParam, KernelError> {
    use crate::device::graph::PatchParam;
    match arg {
        LaunchArg::InPtr {
            slot,
            offset_by_window,
        } => {
            let Some(vid) = find_in_slot(call, slots, slot) else {
                pack.push_u64(0);
                return Ok(PatchParam::Fixed8(0u64.to_le_bytes()));
            };
            if !run.resolvable(vid) {
                let ptr = run.weight_codes_ptr(vid);
                if ptr != 0 {
                    pack.push_u64(ptr);
                    return Ok(PatchParam::Fixed8(ptr.to_le_bytes()));
                }
            }
            if *offset_by_window && !lane_shaped && stage_ptr == 0 {
                let t = run.fire_wide(vid);
                let bpe = poem_compiler::arena::elem_bytes(t.dtype).unwrap_or(2);
                let fan = u64::from(run.plane_fan(vid).max(1));
                let row_bytes = u64::from(t.width) * bpe * fan;
                let ptr = t.ptr.wrapping_add(u64::from(offset_rows) * row_bytes);
                pack.push_u64(ptr);
                Ok(PatchParam::OffsetPtr {
                    base: t.ptr,
                    row_stride_bytes: row_bytes,
                })
            } else {
                let t = run.tensor(vid);
                pack.push_u64(t.ptr);
                Ok(PatchParam::Fixed8(t.ptr.to_le_bytes()))
            }
        }
        LaunchArg::InWidePtr { slot } => {
            let ptr = find_in_slot(call, slots, slot).map_or(0, |vid| run.fire_wide(vid).ptr);
            pack.push_u64(ptr);
            Ok(PatchParam::Fixed8(ptr.to_le_bytes()))
        }
        LaunchArg::InAuxPtr { slot, index } => {
            let ptr = find_in_slot(call, slots, slot).map_or(0, |vid| {
                if let Some((_, pool)) = resolve_kv_pool(run, vid, meta.kv_pool_mode) {
                    match index {
                        0 => pool.keys.ptr,
                        1 => pool.values.ptr,
                        2 => pool.key_scales.ptr,
                        3 => pool.value_scales.ptr,
                        4 => pool.page_indices.ptr,
                        5 => pool.page_indptr.ptr,
                        6 => pool.last_page_lens.ptr,
                        7 => pool.row_valid.ptr,
                        8 => pool.bf16_keys.ptr,
                        9 => pool.bf16_values.ptr,
                        10 => pool.env_min.ptr,
                        11 => pool.env_max.ptr,
                        12 => meta.kv_slab.map_or(0, |s| s.0),
                        13 => meta.kv_slab.map_or(0, |s| s.1),
                        14 => meta.kv_slab.map_or(0, |s| s.2),
                        _ => 0,
                    }
                } else if let Some(pool) =
                    run.recurrent_for_aux(vid, stage_ptr != 0 || lane_shaped || meta.unwindowed)
                {
                    match index {
                        0 => pool.write_state_mask.ptr,
                        _ => 0,
                    }
                } else {
                    run.weight_aux_ptr(vid, *index)
                }
            });
            pack.push_u64(ptr);
            Ok(PatchParam::Fixed8(ptr.to_le_bytes()))
        }
        LaunchArg::OutPtr {
            slot,
            offset_by_window,
        } => {
            let Some(vid) = find_out_slot(call, slots, slot) else {
                pack.push_u64(0);
                return Ok(PatchParam::Fixed8(0u64.to_le_bytes()));
            };
            if *offset_by_window && !lane_shaped && stage_ptr == 0 {
                let t = run.fire_wide(vid);
                let bpe = poem_compiler::arena::elem_bytes(t.dtype).unwrap_or(2);
                let fan = u64::from(run.plane_fan(vid).max(1));
                let row_bytes = u64::from(t.width) * bpe * fan;
                let ptr = t.ptr.wrapping_add(u64::from(offset_rows) * row_bytes);
                pack.push_u64(ptr);
                Ok(PatchParam::OffsetPtr {
                    base: t.ptr,
                    row_stride_bytes: row_bytes,
                })
            } else {
                let t = run.tensor(vid);
                pack.push_u64(t.ptr);
                Ok(PatchParam::Fixed8(t.ptr.to_le_bytes()))
            }
        }
        LaunchArg::OutWidePtr { slot } => {
            let ptr = find_out_slot(call, slots, slot).map_or(0, |vid| run.fire_wide(vid).ptr);
            pack.push_u64(ptr);
            Ok(PatchParam::Fixed8(ptr.to_le_bytes()))
        }
        LaunchArg::KvPages { slot, plane, .. } => {
            let ptr = find_in_slot(call, slots, slot)
                .or(meta.kv_cache)
                .and_then(|vid| resolve_kv_pool(run, vid, meta.kv_pool_mode))
                .map_or(0, |(_, pool)| match plane {
                    0 => pool.keys.ptr,
                    1 => pool.values.ptr,
                    2 => pool.key_scales.ptr,
                    3 => pool.value_scales.ptr,
                    _ => 0,
                });
            pack.push_u64(ptr);
            Ok(PatchParam::Fixed8(ptr.to_le_bytes()))
        }
        LaunchArg::PoolSegments { .. } => {
            pack.push_u64(0);
            Ok(PatchParam::Fixed8(0u64.to_le_bytes()))
        }
        LaunchArg::SeqKvMeta => {
            pack.push_u64(seq_kv_meta_ptr);
            Ok(PatchParam::Fixed8(seq_kv_meta_ptr.to_le_bytes()))
        }
        LaunchArg::StepPlan => {
            pack.push_u64(step_plan_ptr);
            Ok(PatchParam::Fixed8(step_plan_ptr.to_le_bytes()))
        }
        LaunchArg::StateRows {
            slot,
            conv,
            atoms_attr,
        } => {
            let Some(vid) = find_in_slot(call, slots, slot).or(meta.state_cache) else {
                return Err(KernelError::Backend {
                    op: "poem_state_rows",
                    detail: format!("unknown state cache slot `{slot}`"),
                });
            };
            let pool = if stage_ptr != 0 || lane_shaped || meta.unwindowed {
                run.recurrent_absolute(vid)
            } else {
                run.recurrent(vid)
            };
            let atoms = if !atoms_attr.is_empty() {
                if let Some(a) = find_attr(call, slots, atoms_attr) {
                    a.as_u32()
                } else if let Some(v) = find_any_slot(call, slots, atoms_attr) {
                    run.tensor(v).width
                } else {
                    return Err(KernelError::Backend {
                        op: "poem_state_rows",
                        detail: format!(
                            "unknown atoms_attr `{atoms_attr}` for state slot `{slot}`"
                        ),
                    });
                }
            } else if *conv {
                pool.conv_slab.width
            } else {
                pool.slab.width
            };
            let sr = if *conv {
                pool.rows("poem_state_rows", pool.conv_slab, pool.conv_stride, atoms)
            } else {
                pool.rows("poem_state_rows", pool.slab, pool.slot_stride_elems, atoms)
            }
            .map_err(|e| KernelError::Backend {
                op: "poem_state_rows",
                detail: format!("state rows for `{slot}`: {e}"),
            })?;
            pack.push_state_rows(&sr);
            Ok(PatchParam::Fixed8(0u64.to_le_bytes()))
        }
        LaunchArg::RsWrite { slot, conv: _ } => {
            let Some(vid) = find_in_slot(call, slots, slot).or(meta.state_cache) else {
                return Err(KernelError::Backend {
                    op: "poem_rs_write",
                    detail: format!("unknown state cache slot `{slot}`"),
                });
            };
            // The lanes `STATE_ROWS` of the slot reads: the mask is a table
            // a lane, indexed as the rows' ids are.
            let pool = if stage_ptr != 0 || lane_shaped || meta.unwindowed {
                run.recurrent_absolute(vid)
            } else {
                run.recurrent(vid)
            };
            pack.push_u32(u32::from(pool.write_state));
            pack.push_u64(pool.write_state_mask.ptr);
            Ok(PatchParam::Fixed8(0u64.to_le_bytes()))
        }
        LaunchArg::Tickets { count } => {
            let ptr = tickets(run, *count)?;
            pack.push_u64(ptr);
            Ok(PatchParam::Fixed8(ptr.to_le_bytes()))
        }
        LaunchArg::RaggedIndptr { slot } => {
            let ptr = if meta.ragged_indptr_ptr != 0 {
                meta.ragged_indptr_ptr
            } else {
                find_in_slot(call, slots, slot)
                    .or(meta.ragged_slot)
                    .map_or_else(|| run.qo_indptr().ptr, |vid| run.ragged_q(vid).indptr.ptr)
            };
            pack.push_u64(ptr);
            Ok(PatchParam::Fixed8(ptr.to_le_bytes()))
        }
        LaunchArg::GridBase { index } => {
            let v = meta.grid_bases.get(*index as usize).copied().unwrap_or(0);
            pack.push_u32(v);
            Ok(PatchParam::Fixed4(v.to_le_bytes()))
        }
        LaunchArg::ExpertTable { slot } => {
            let ptr = find_in_slot(call, slots, slot)
                .or(meta.expert_bank)
                .map_or(0, |vid| run.bank_table(vid).table);
            pack.push_u64(ptr);
            Ok(PatchParam::Fixed8(ptr.to_le_bytes()))
        }
        LaunchArg::ExpertWindowBase { slot } => {
            let ptr = find_in_slot(call, slots, slot)
                .or(meta.expert_bank)
                .map_or(0, |vid| {
                    let tbl = run.bank_table(vid);
                    if tbl.tabled() && tbl.window.0 != 0 && tbl.window.1 > 0 {
                        tbl.window.0
                    } else if tbl.tabled() {
                        run.weight_codes_ptr(vid)
                    } else {
                        0
                    }
                });
            pack.push_u64(ptr);
            Ok(PatchParam::Fixed8(ptr.to_le_bytes()))
        }
        LaunchArg::TmaMap {
            slot,
            plane,
            dims,
            box_dims,
            strides,
            dtype,
            swizzle,
            byte_offset,
            tma_fmt,
            from_expert_window,
        } => {
            #[cfg(all(feature = "cuda", not(feature = "rocm")))]
            {
                let Some((ptr, eff_dims)) = resolve_tma_map_target(
                    run,
                    call,
                    slots,
                    slot,
                    *plane,
                    *dims,
                    *strides,
                    *byte_offset,
                    *from_expert_window,
                    scratch_ptr,
                    zeroed_ptr,
                    meta,
                ) else {
                    return Err(KernelError::Backend {
                        op: "poem_tma_map",
                        detail: format!(
                            "TMA map for `{slot}` (plane {plane}, offset {byte_offset}) could not resolve a valid 16B-aligned base pointer"
                        ),
                    });
                };
                let raw = encode_tma_map(
                    ptr, eff_dims, *box_dims, *strides, *dtype, *swizzle, *tma_fmt,
                )?;
                pack.push_tma_map(&raw);
                Ok(PatchParam::Fixed8(0u64.to_le_bytes()))
            }
            #[cfg(not(all(feature = "cuda", not(feature = "rocm"))))]
            {
                let _ = (
                    slot,
                    plane,
                    dims,
                    box_dims,
                    strides,
                    dtype,
                    swizzle,
                    byte_offset,
                    tma_fmt,
                    from_expert_window,
                );
                Err(KernelError::Backend {
                    op: "poem_tma_map",
                    detail: "TMA tensor maps are unsupported on this backend".into(),
                })
            }
        }
        LaunchArg::TmaNull => {
            #[cfg(all(feature = "cuda", not(feature = "rocm")))]
            {
                pack.push_tma_map(&[0u64; 16]);
                Ok(PatchParam::Fixed8(0u64.to_le_bytes()))
            }
            #[cfg(not(all(feature = "cuda", not(feature = "rocm"))))]
            {
                Err(KernelError::Backend {
                    op: "poem_tma_map",
                    detail: "TMA tensor maps are unsupported on this backend".into(),
                })
            }
        }
        LaunchArg::LiveRows => {
            pack.push_u32(live_rows);
            Ok(PatchParam::LiveRows)
        }
        LaunchArg::BucketRows => {
            pack.push_u32(bucket_rows);
            Ok(PatchParam::Fixed4(bucket_rows.to_le_bytes()))
        }
        LaunchArg::DeviceWindowPtr => {
            pack.push_u64(stage_ptr);
            Ok(PatchParam::Fixed8(stage_ptr.to_le_bytes()))
        }
        LaunchArg::Attr { name } => match find_attr(call, slots, name) {
            Some(BoundAttr::U32(v)) => {
                pack.push_u32(*v);
                Ok(PatchParam::Fixed4(v.to_le_bytes()))
            }
            Some(BoundAttr::I32(v)) => {
                pack.push_i32(*v);
                Ok(PatchParam::Fixed4(v.to_le_bytes()))
            }
            Some(BoundAttr::F32(v)) => {
                let bits = v.to_bits();
                pack.push_f32(*v);
                Ok(PatchParam::Fixed4(bits.to_le_bytes()))
            }
            Some(BoundAttr::Bool(b)) => {
                let v = u32::from(*b);
                pack.push_u32(v);
                Ok(PatchParam::Fixed4(v.to_le_bytes()))
            }
            _ => {
                pack.push_u32(0);
                Ok(PatchParam::Fixed4(0u32.to_le_bytes()))
            }
        },
        LaunchArg::Cols { slot } => {
            let w = find_any_slot(call, slots, slot).map_or(0, |v| run.tensor(v).width);
            pack.push_u32(w);
            Ok(PatchParam::Fixed4(w.to_le_bytes()))
        }
        LaunchArg::Stride { slot } => {
            let w = find_any_slot(call, slots, slot).map_or(0, |v| run.tensor(v).width);
            pack.push_u32(w);
            Ok(PatchParam::Fixed4(w.to_le_bytes()))
        }
        LaunchArg::ScratchPtr => {
            pack.push_u64(scratch_ptr);
            Ok(PatchParam::Fixed8(scratch_ptr.to_le_bytes()))
        }
        LaunchArg::ScratchPtrOffset(off) => {
            let ptr = scratch_ptr.wrapping_add(*off);
            pack.push_u64(ptr);
            Ok(PatchParam::Fixed8(ptr.to_le_bytes()))
        }
        LaunchArg::ExtraPtr => {
            pack.push_u64(meta.extra_ptr);
            Ok(PatchParam::Fixed8(meta.extra_ptr.to_le_bytes()))
        }
        LaunchArg::ZeroedScratchPtr => {
            pack.push_u64(zeroed_ptr);
            Ok(PatchParam::Fixed8(zeroed_ptr.to_le_bytes()))
        }
        LaunchArg::NullPtr => {
            pack.push_u64(0);
            Ok(PatchParam::Fixed8(0u64.to_le_bytes()))
        }
        LaunchArg::ConstU32(v) => {
            pack.push_u32(*v);
            Ok(PatchParam::Fixed4(v.to_le_bytes()))
        }
        LaunchArg::ConstI32(v) => {
            pack.push_i32(*v);
            Ok(PatchParam::Fixed4(v.to_le_bytes()))
        }
        LaunchArg::ConstF32(v) => {
            let bits = v.to_bits();
            pack.push_f32(*v);
            Ok(PatchParam::Fixed4(bits.to_le_bytes()))
        }
        LaunchArg::ConstU64(v) => {
            pack.push_u64(*v);
            Ok(PatchParam::Fixed8(v.to_le_bytes()))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn score_gather_and_scatter_resolve_via_manifest() {
        let gather =
            resolve_manifest_fire("attn.score_gather", 4, 0, 128).expect("attn.score_gather");
        assert_eq!(gather.kernel.name, "pie_score_gather");
        assert!(
            gather.kernel.root.is_some(),
            "manifest source `{}` must resolve to a carried kernel unit",
            gather.kernel.file
        );
        assert_eq!(gather.launch.grid, [4, 1, 1]);
        assert_eq!(gather.launch.block, [256, 1, 1]);

        let scatter =
            resolve_manifest_fire("attn.score_scatter", 8, 2, 256).expect("attn.score_scatter");
        assert_eq!(scatter.kernel.name, "pie_score_scatter");
        assert!(
            scatter.kernel.root.is_some(),
            "manifest source `{}` must resolve to a carried kernel unit",
            scatter.kernel.file
        );
        assert_eq!(scatter.launch.grid, [8, 1, 1]);
        assert_eq!(scatter.launch.block, [256, 1, 1]);
    }
}

#[cfg(all(test, feature = "rocm"))]
mod rocm_attn_manifest_tests {
    use poem::star::pattern::{CallSnapshot, DevSnapshot, eval_configure_variants};
    use poem_ir::{BoundAttr, Dtype, KernelImpl};

    /// Qwen3.5's gated head norm and packed SwiGLU take main's kernels
    /// (rmsnorm_gated_f32_lanes, mlp_swiglu_vec8) where their shapes hold,
    /// the general kernels elsewhere.
    #[test]
    fn rocm_gated_norm_and_swiglu_take_mains_kernels() {
        let specs = poem_compiler::kernels::builtin_specs("rocm");
        let cfg = |sym: &str| {
            let KernelImpl::PoemConfigure(cfg) = &specs
                .iter()
                .find(|s| s.symbol == sym)
                .unwrap_or_else(|| panic!("rocm declares {sym}"))
                .impl_
            else {
                panic!("PoemConfigure");
            };
            cfg.clone()
        };
        let dev = DevSnapshot {
            target: "rocm".to_owned(),
            sm_major: 9,
            sm_minor: 4,
            sm_count: 304,
            max_smem: 65536,
            max_smem_optin: 65536,
            ipc_p2p: false,
            max_storage_buffers: 16,
            launch_ns: None,
            cached_gbps: None,
            rows_vec: false,
            ..Default::default()
        };
        let first = |sym: &str, slots: &[(&str, u32, Dtype)], attrs: &[(&str, BoundAttr)]| {
            let mut call = CallSnapshot {
                symbol: sym.to_owned(),
                bucket_rows: 600,
                fan: 1,
                ..Default::default()
            };
            for &(slot, cols, dt) in slots {
                call.dtypes.insert(slot.into(), dt);
                call.cols.insert(slot.into(), cols);
            }
            for (k, v) in attrs {
                call.attrs.insert((*k).into(), v.clone());
            }
            eval_configure_variants(&cfg(sym), &call, &dev)
                .expect("configure evaluates")
                .map(|plan| match &plan.passes[0] {
                    poem_ir::PassOp::Launch(p) => p.entry.clone(),
                    other => panic!("expected a launch, got {other:?}"),
                })
        };
        let norm = |x: Dtype, w: Dtype| {
            first(
                "fused.rmsnorm_gated",
                &[
                    ("x", 2048, x),
                    ("gate", 2048, Dtype::Bf16),
                    ("weight", 128, w),
                    ("y", 2048, Dtype::Bf16),
                ],
                &[
                    ("head_dim", BoundAttr::U32(128)),
                    ("eps", BoundAttr::F32(1e-6)),
                ],
            )
        };
        assert_eq!(
            norm(Dtype::F32, Dtype::F32).as_deref(),
            Some("::pie::elemwise::rmsnorm_gated_f32_lanes<::pie::bf16, 16>")
        );
        assert_eq!(
            norm(Dtype::Bf16, Dtype::Bf16).as_deref(),
            Some("pie_rmsnorm_gated_bf16")
        );
        let glu = |inter: u32, act: &str| {
            first(
                "fused.glu",
                &[
                    ("packed", 2 * inter, Dtype::Bf16),
                    ("y", inter, Dtype::Bf16),
                ],
                &[
                    ("act", BoundAttr::Str(act.into())),
                    ("inter", BoundAttr::U32(inter)),
                ],
            )
        };
        assert_eq!(
            glu(3584, "swiglu").as_deref(),
            Some("::pie::linear::mlp_swiglu_vec8<::pie::bf16>")
        );
        assert_eq!(glu(3584, "geglu_tanh").as_deref(), Some("pie_glu_bf16"));
        assert_eq!(glu(3580, "swiglu").as_deref(), Some("pie_glu_bf16"));
        // Gemma's query on a layer that reads another's KV: main's one-pass
        // norm and partial rotation, attrs positional as the binder states
        // them (rotated, head_dim, rotary_dim, span, theta, eps).
        let norm_rope = |weight: u32| {
            first(
                "fused.norm_rope",
                &[
                    ("x", 2048, Dtype::Bf16),
                    ("positions", 1, Dtype::I32),
                    ("weight", weight, Dtype::Bf16),
                    ("q_out", 2048, Dtype::Bf16),
                ],
                &[
                    ("0", BoundAttr::Str("first".into())),
                    ("1", BoundAttr::U32(256)),
                    ("2", BoundAttr::U32(64)),
                    ("3", BoundAttr::U32(128)),
                    ("4", BoundAttr::F32(10000.0)),
                    ("5", BoundAttr::F32(1e-6)),
                ],
            )
        };
        assert_eq!(
            norm_rope(256).as_deref(),
            Some("::pie::elemwise::q_rmsnorm_rope_partial<128>")
        );
        assert_eq!(norm_rope(2048), None);
    }

    /// The norm-folded MLP's gate_up epilogue follows its gating: Qwen's
    /// SwiGLU (EPI 1, the plan as it was), Gemma's GEGLU (EPI 2); any other
    /// gating declines.
    #[test]
    fn rocm_norm_mlp_gate_up_epilogue_follows_the_gating() {
        let specs = poem_compiler::kernels::builtin_specs("rocm");
        let KernelImpl::PoemConfigure(cfg) = &specs
            .iter()
            .find(|s| s.symbol == "fused.residual_add_rmsnorm_matmul_swiglu_matmul")
            .expect("rocm declares the norm MLP")
            .impl_
        else {
            panic!("PoemConfigure");
        };
        let dev = DevSnapshot {
            target: "rocm".to_owned(),
            sm_major: 9,
            sm_minor: 4,
            sm_count: 304,
            max_smem: 65536,
            max_smem_optin: 65536,
            ipc_p2p: false,
            max_storage_buffers: 16,
            launch_ns: None,
            cached_gbps: None,
            rows_vec: false,
            ..Default::default()
        };
        let first = |k: u32, inter: u32, act: Option<&str>| {
            let mut call = CallSnapshot {
                symbol: "fused.residual_add_rmsnorm_matmul_swiglu_matmul".to_owned(),
                bucket_rows: 1,
                ..Default::default()
            };
            for (slot, cols) in [
                ("x", k),
                ("y", k),
                ("weight", k),
                ("gate_up", k),
                ("down", inter),
                ("y_out", k),
                ("out", k),
                ("z", k),
            ] {
                call.dtypes.insert(slot.into(), Dtype::Bf16);
                call.cols.insert(slot.into(), cols);
            }
            call.attrs.insert("eps".into(), BoundAttr::F32(1e-6));
            call.attrs
                .insert("intermediate".into(), BoundAttr::U32(inter));
            if let Some(act) = act {
                call.attrs.insert("act".into(), BoundAttr::Str(act.into()));
            }
            eval_configure_variants(cfg, &call, &dev)
                .expect("configure evaluates")
                .map(|plan| match &plan.passes[0] {
                    poem_ir::PassOp::Launch(p) => p.entry.clone(),
                    other => panic!("expected a launch, got {other:?}"),
                })
        };
        let swiglu = first(1024, 3072, Some("swiglu")).expect("Qwen3's MLP is served");
        assert_eq!(
            first(1024, 3072, None).as_deref(),
            Some(swiglu.as_str()),
            "no act is SwiGLU"
        );
        assert!(swiglu.ends_with(", 1>"), "SwiGLU on EPI 1: {swiglu}");
        let geglu = first(2560, 10_240, Some("geglu_tanh")).expect("Gemma's MLP is served");
        assert!(
            geglu.starts_with("::pie::linear::pie_skinny_norm_bf16<1,") && geglu.ends_with(", 2>"),
            "GEGLU on EPI 2: {geglu}"
        );
        assert_eq!(
            first(2560, 10_240, Some("situ")),
            None,
            "other gatings decline"
        );
    }

    /// gpt-oss-20b's decode on main's kernels: the residual norm on the
    /// packed row kernel, the attention sink on `sink_rescale`'s math, the
    /// experts' bias sum on `moe_bias_sum` over the placed bias bank.
    #[test]
    fn rocm_gpt_oss_norm_sink_and_bias_sum_take_mains_kernels() {
        let specs = poem_compiler::kernels::builtin_specs("rocm");
        let cfg = |sym: &str| match &specs
            .iter()
            .find(|s| s.symbol == sym)
            .unwrap_or_else(|| panic!("rocm catalog missing `{sym}`"))
            .impl_
        {
            KernelImpl::PoemConfigure(cfg) => cfg.clone(),
            _ => panic!("`{sym}` must be PoemConfigure"),
        };
        let dev = DevSnapshot {
            target: "rocm".to_owned(),
            sm_major: 9,
            sm_minor: 4,
            sm_count: 304,
            max_smem: 65536,
            max_smem_optin: 65536,
            ipc_p2p: false,
            max_storage_buffers: 16,
            launch_ns: None,
            cached_gbps: None,
            rows_vec: false,
            ..Default::default()
        };
        let entry = |sym: &str, slots: &[(&str, Dtype, u32)], attrs: &[(&str, BoundAttr)]| {
            let mut call = CallSnapshot {
                symbol: sym.to_owned(),
                bucket_rows: 1,
                ..Default::default()
            };
            for (slot, dt, cols) in slots {
                call.dtypes.insert((*slot).into(), *dt);
                call.cols.insert((*slot).into(), *cols);
            }
            for (name, v) in attrs {
                call.attrs.insert((*name).into(), v.clone());
            }
            let plan = eval_configure_variants(&cfg(sym), &call, &dev)
                .expect("configure evaluates")
                .unwrap_or_else(|| panic!("`{sym}` declined gpt-oss's shape"));
            match &plan.passes[0] {
                poem_ir::PassOp::Launch(p) => p.entry.clone(),
                other => panic!("expected a launch, got {other:?}"),
            }
        };
        let b = Dtype::Bf16;
        assert_eq!(
            entry(
                "fused.residual_add_rmsnorm",
                &[
                    ("x", b, 2880),
                    ("y", b, 2880),
                    ("weight", b, 2880),
                    ("y_out", b, 2880),
                    ("out", b, 2880)
                ],
                &[("eps", BoundAttr::F32(1e-5))],
            ),
            "::pie::elemwise::residual_add_rmsnorm<::pie::bf16, 256, false>"
        );
        assert_eq!(
            entry(
                "fused.sink",
                &[
                    ("o", b, 64 * 64),
                    ("lse", Dtype::F32, 64),
                    ("sink", b, 64),
                    ("y", b, 64 * 64)
                ],
                &[("head_dim", BoundAttr::U32(64))],
            ),
            "::pie::attn::pie_sink_rescale<::pie::bf16, ::pie::bf16, 8>"
        );
        assert_eq!(
            entry(
                "fused.moe_bias_sum",
                &[
                    ("x", b, 2880),
                    ("bias", b, 2880),
                    ("routes", Dtype::I32, 4),
                    ("weights", Dtype::F32, 4),
                    ("y", b, 2880)
                ],
                &[],
            ),
            "::pie::linear::moe_bias_sum<::pie::bf16>"
        );
    }

    #[test]
    fn rocm_attn_paged_decode_selects_mfma_and_prefill_selects_mfma_with_k1_fallback() {
        let specs = poem_compiler::kernels::builtin_specs("rocm");
        let spec = specs
            .iter()
            .find(|s| s.symbol == "attn.paged")
            .expect("rocm catalog exposes attn.paged");
        let KernelImpl::PoemConfigure(cfg) = &spec.impl_ else {
            panic!("attn.paged must be PoemConfigure");
        };
        let mi300x = DevSnapshot {
            target: "rocm".to_owned(),
            sm_major: 9,
            sm_minor: 4,
            sm_count: 304,
            max_smem: 65536,
            max_smem_optin: 65536,
            ipc_p2p: false,
            max_storage_buffers: 16,
            launch_ns: None,
            cached_gbps: None,
            rows_vec: false,
            ..Default::default()
        };

        // 1. Qwen3-0.6B decode (head_dim=128, q_heads=16, kv_heads=8, group=2):
        //    must resolve to `paged_decode_mfma` + `merge_partials`, NEVER scalar `pie_paged_attn_bf16`.
        let mut decode_call = CallSnapshot {
            symbol: "attn.paged".to_owned(),
            bucket_rows: 1,
            ..Default::default()
        };
        decode_call.dtypes.insert("q".into(), Dtype::Bf16);
        decode_call
            .attrs
            .insert("head_dim".into(), BoundAttr::U32(128));
        decode_call
            .attrs
            .insert("q_heads".into(), BoundAttr::U32(16));
        decode_call
            .attrs
            .insert("kv_heads".into(), BoundAttr::U32(8));
        decode_call
            .attrs
            .insert("causal".into(), BoundAttr::Bool(true));
        decode_call
            .attrs
            .insert("is_decode".into(), BoundAttr::Bool(true));
        decode_call
            .attrs
            .insert("hnd_layout".into(), BoundAttr::Bool(false));
        decode_call
            .attrs
            .insert("has_mask".into(), BoundAttr::Bool(false));
        let dec = eval_configure_variants(cfg, &decode_call, &mi300x)
            .expect("decode configure succeeds")
            .expect("decode variant matches");
        assert_eq!(
            dec.step_prepare.as_ref().map(|p| p.pass.entry.as_str()),
            Some("pie_paged_mfma_decode_prepare"),
            "decode must use MFMA step_prepare"
        );
        // Verify default `chunk_floor_tokens = 64` (matching `kernels_rocm/tuning.rs`)
        // is forwarded to `pie_paged_mfma_decode_prepare`, and precomputed `scale_log2`
        // is passed to `pie_paged_decode_mfma`.
        let prep_args = &dec.step_prepare.as_ref().unwrap().pass.args;
        assert_eq!(
            prep_args.last(),
            Some(&poem_ir::LaunchArg::ConstU32(64)),
            "MFMA decode prepare must default chunk_floor_tokens to 64 (not 256)"
        );
        assert_eq!(dec.passes.len(), 2, "MFMA decode runs work + merge");
        fn pass_entry(op: &poem_ir::PassOp) -> &str {
            match op {
                poem_ir::PassOp::Launch(p) => p.entry.as_str(),
                other => panic!("expected Launch pass, got {other:?}"),
            }
        }
        assert!(
            pass_entry(&dec.passes[0])
                .contains("pie_paged_decode_mfma<128, 2, false, 8, false, false>"),
            "decode work pass must select MFMA kernel, got `{}`",
            pass_entry(&dec.passes[0])
        );
        assert_eq!(
            pass_entry(&dec.passes[1]),
            "::pie::attn::pie_paged_merge_partials<128>"
        );

        // 2. Qwen3-0.6B short prefill (bucket_rows=16, group 2, is_decode=false):
        //    32 query rows, a prefix-cache hit's shape: the KV-unsplit MFMA
        //    prefill declines, and the built-in split prefill serves it.
        let mut prefill_call = decode_call.clone();
        prefill_call.bucket_rows = 16;
        prefill_call
            .attrs
            .insert("is_decode".into(), BoundAttr::Bool(false));
        assert!(
            eval_configure_variants(cfg, &prefill_call, &mi300x)
                .expect("prefill configure succeeds")
                .is_none(),
            "a few query rows decline the MFMA prefill for the split prefill"
        );
        //    At 256 query rows (16 rows, group 16) the MFMA prefill fills the
        //    device: `pie_paged_prefill_mfma<128, false, true, false>`.
        prefill_call
            .attrs
            .insert("q_heads".into(), BoundAttr::U32(128));
        let pre = eval_configure_variants(cfg, &prefill_call, &mi300x)
            .expect("prefill configure succeeds")
            .expect("prefill variant matches");
        assert_eq!(
            pre.step_prepare.as_ref().map(|p| p.pass.entry.as_str()),
            Some("pie_paged_mfma_prefill_prepare")
        );
        assert_eq!(pre.passes.len(), 1);
        assert_eq!(
            pass_entry(&pre.passes[0]),
            "::pie::attn::pie_paged_prefill_mfma<128, false, true, false>"
        );

        // 3. deepseek4(experts=16,layers=5,size=v4_flash) wide GQA (hd=512, q_heads=64, kv_heads=1, group=64):
        //    prefill routes to `pie_paged_prefill_wide_mfma<512, false, true, false>`
        //    and never selects uncompilable `paged_decode<512, 64, 1>`.
        let mut dsv4_call = decode_call.clone();
        dsv4_call.bucket_rows = 1;
        dsv4_call
            .attrs
            .insert("head_dim".into(), BoundAttr::U32(512));
        dsv4_call.attrs.insert("q_heads".into(), BoundAttr::U32(64));
        dsv4_call.attrs.insert("kv_heads".into(), BoundAttr::U32(1));
        dsv4_call
            .attrs
            .insert("is_decode".into(), BoundAttr::Bool(false));
        let dsv4_pre = eval_configure_variants(cfg, &dsv4_call, &mi300x)
            .expect("dsv4 wide prefill configure succeeds")
            .expect("dsv4 wide prefill variant matches");
        assert_eq!(
            pass_entry(&dsv4_pre.passes[0]),
            "::pie::attn::pie_paged_prefill_wide_mfma<512, false, true, false>"
        );
        // A masked head-512 prefill (Gemma 4's global layers) declines: the
        // wide MFMA kernel spills 20-28 B/lane under a mask, and the built-in
        // `paged_prefill_wide_masked<512>` serves it at 0 scratch. Head 64
        // keeps its masked MFMA instantiation (0 scratch).
        let mut masked_512 = dsv4_call.clone();
        masked_512
            .attrs
            .insert("has_mask".into(), BoundAttr::Bool(true));
        assert!(
            eval_configure_variants(cfg, &masked_512, &mi300x)
                .expect("masked 512 configure evaluates")
                .is_none(),
            "a masked head-512 prefill must decline to the built-in masked kernel"
        );

        // 4. Softcap fallback: must fall back cleanly to `pie_paged_attn_bf16`.
        let mut softcap_call = decode_call.clone();
        softcap_call
            .attrs
            .insert("softcap".into(), BoundAttr::F32(30.0));
        let fb = eval_configure_variants(cfg, &softcap_call, &mi300x)
            .expect("softcap configure succeeds")
            .expect("softcap variant matches");
        assert_eq!(pass_entry(&fb.passes[0]), "pie_paged_attn_bf16");
    }

    #[test]
    fn rocm_qwen3_0_6b_decode_fuses_norm_and_swiglu_into_skinny_gemv() {
        let specs = poem_compiler::kernels::builtin_specs("rocm");
        let mi300x = DevSnapshot {
            target: "rocm".to_owned(),
            sm_major: 9,
            sm_minor: 4,
            sm_count: 304,
            max_smem: 65536,
            max_smem_optin: 65536,
            ipc_p2p: false,
            max_storage_buffers: 16,
            launch_ns: None,
            cached_gbps: None,
            rows_vec: false,
            ..Default::default()
        };
        let find_spec = |sym: &str| {
            specs
                .iter()
                .find(|s| s.symbol == sym)
                .unwrap_or_else(|| panic!("rocm catalog missing `{sym}`"))
        };
        fn pass_launch(op: &poem_ir::PassOp) -> &poem_ir::LaunchPass {
            match op {
                poem_ir::PassOp::Launch(p) => p,
                other => panic!("expected Launch pass, got {other:?}"),
            }
        }

        // 1. fused.residual_add_rmsnorm_matmul (Qwen3-0.6B QKV: m=1, k=1024, n=4096)
        let norm_mm = find_spec("fused.residual_add_rmsnorm_matmul");
        assert!(
            norm_mm.forbids_aliasing,
            "multi-block norm-prologue GEMV must forbid y_out/y aliasing"
        );
        let KernelImpl::PoemConfigure(norm_mm_cfg) = &norm_mm.impl_ else {
            panic!("fused.residual_add_rmsnorm_matmul must be PoemConfigure");
        };
        let mut qkv_call = CallSnapshot {
            symbol: "fused.residual_add_rmsnorm_matmul".to_owned(),
            bucket_rows: 1,
            ..Default::default()
        };
        for (slot, cols) in [
            ("x", 1024u32),
            ("y", 1024),
            ("weight", 1024),
            ("w", 1024),
            ("y_out", 1024),
            ("out", 1024),
            ("z", 4096),
        ] {
            qkv_call.dtypes.insert(slot.into(), Dtype::Bf16);
            qkv_call.cols.insert(slot.into(), cols);
        }
        qkv_call
            .attrs
            .insert("plus_one".into(), BoundAttr::Bool(false));
        qkv_call.attrs.insert("eps".into(), BoundAttr::F32(1e-6));
        let qkv_plan = eval_configure_variants(norm_mm_cfg, &qkv_call, &mi300x)
            .expect("norm_mm decode configure succeeds")
            .expect("norm_mm decode matches");
        assert_eq!(qkv_plan.passes.len(), 1);
        let qkv_p = pass_launch(&qkv_plan.passes[0]);
        assert_eq!(
            qkv_p.entry,
            "::pie::linear::pie_skinny_norm_bf16<1, 1, 2, 0>"
        );
        assert_eq!(qkv_p.grid, [304, 1, 1]);
        assert_eq!(qkv_p.block, [64, 12, 1]);
        assert_eq!(qkv_p.shared_mem_bytes, 2048);

        let mut qkv_prefill = qkv_call.clone();
        qkv_prefill.bucket_rows = 16;
        assert!(
            eval_configure_variants(norm_mm_cfg, &qkv_prefill, &mi300x)
                .expect("norm_mm prefill configure succeeds")
                .is_none(),
            "norm_mm must decline at prefill (m=16) so hipBLASLt handles it"
        );

        // 2. fused.residual_add_rmsnorm_matmul_swiglu_matmul (Qwen3-0.6B MLP: k=1024, inter=3072, n=1024)
        let norm_mlp = find_spec("fused.residual_add_rmsnorm_matmul_swiglu_matmul");
        assert!(
            norm_mlp.forbids_aliasing,
            "multi-block norm-prologue MLP must forbid y_out/y aliasing"
        );
        let KernelImpl::PoemConfigure(norm_mlp_cfg) = &norm_mlp.impl_ else {
            panic!("fused.residual_add_rmsnorm_matmul_swiglu_matmul must be PoemConfigure");
        };
        let mut mlp_call = CallSnapshot {
            symbol: "fused.residual_add_rmsnorm_matmul_swiglu_matmul".to_owned(),
            bucket_rows: 1,
            ..Default::default()
        };
        for (slot, cols) in [
            ("x", 1024u32),
            ("y", 1024),
            ("weight", 1024),
            ("gate_up", 1024),
            ("down", 3072),
            ("y_out", 1024),
            ("out", 1024),
            ("z", 1024),
        ] {
            mlp_call.dtypes.insert(slot.into(), Dtype::Bf16);
            mlp_call.cols.insert(slot.into(), cols);
        }
        mlp_call
            .attrs
            .insert("plus_one".into(), BoundAttr::Bool(false));
        mlp_call.attrs.insert("eps".into(), BoundAttr::F32(1e-6));
        mlp_call
            .attrs
            .insert("intermediate".into(), BoundAttr::U32(3072));
        let mlp_plan = eval_configure_variants(norm_mlp_cfg, &mlp_call, &mi300x)
            .expect("norm_mlp decode configure succeeds")
            .expect("norm_mlp decode matches");
        assert_eq!(mlp_plan.passes.len(), 2);
        assert_eq!(mlp_plan.scratch_bytes, 3072 * 2);
        let p1 = pass_launch(&mlp_plan.passes[0]);
        assert_eq!(p1.entry, "::pie::linear::pie_skinny_norm_bf16<1, 2, 2, 1>");
        assert_eq!(p1.grid, [304, 1, 1]);
        assert_eq!(p1.block, [64, 16, 1]);
        assert_eq!(p1.shared_mem_bytes, 2048);
        let p2 = pass_launch(&mlp_plan.passes[1]);
        assert_eq!(
            p2.entry,
            "::pie::linear::pie_skinny_bf16<1, 1, 4, 0, false>"
        );
        assert_eq!(p2.grid, [304, 1, 1]);
        assert_eq!(p2.block, [64, 12, 1]);
        assert_eq!(p2.shared_mem_bytes, 3072 * 2);

        let mut mlp_prefill = mlp_call.clone();
        mlp_prefill.bucket_rows = 16;
        assert!(
            eval_configure_variants(norm_mlp_cfg, &mlp_prefill, &mi300x)
                .expect("norm_mlp prefill configure succeeds")
                .is_none(),
            "norm_mlp must decline at prefill (m=16)"
        );

        // 3. fused.matmul_swiglu_matmul (m=1, k=1024, inter=3072, n=1024)
        let plain_mlp = find_spec("fused.matmul_swiglu_matmul");
        let KernelImpl::PoemConfigure(plain_mlp_cfg) = &plain_mlp.impl_ else {
            panic!("fused.matmul_swiglu_matmul must be PoemConfigure");
        };
        let mut pm_call = CallSnapshot {
            symbol: "fused.matmul_swiglu_matmul".to_owned(),
            bucket_rows: 1,
            ..Default::default()
        };
        for (slot, cols) in [
            ("act", 1024u32),
            ("gate_up", 1024),
            ("down", 3072),
            ("y", 1024),
        ] {
            pm_call.dtypes.insert(slot.into(), Dtype::Bf16);
            pm_call.cols.insert(slot.into(), cols);
        }
        pm_call
            .attrs
            .insert("intermediate".into(), BoundAttr::U32(3072));
        let pm_plan = eval_configure_variants(plain_mlp_cfg, &pm_call, &mi300x)
            .expect("matmul_swiglu_matmul decode configure succeeds")
            .expect("matmul_swiglu_matmul decode matches");
        assert_eq!(pm_plan.passes.len(), 2);
        assert_eq!(
            pass_launch(&pm_plan.passes[0]).entry,
            "::pie::linear::pie_skinny_bf16<1, 2, 2, 1, false>"
        );
        assert_eq!(
            pass_launch(&pm_plan.passes[1]).entry,
            "::pie::linear::pie_skinny_bf16<1, 1, 4, 0, false>"
        );
    }

    #[test]
    fn rocm_skinny_catalog_instantiations_have_zero_scratch() {
        use std::collections::BTreeSet;
        use std::path::PathBuf;
        use std::process::Command;

        let specs = poem_compiler::kernels::builtin_specs("rocm");
        let mi300x = DevSnapshot {
            target: "rocm".to_owned(),
            sm_major: 9,
            sm_minor: 4,
            sm_count: 304,
            max_smem: 65536,
            max_smem_optin: 65536,
            ipc_p2p: false,
            max_storage_buffers: 16,
            launch_ns: None,
            cached_gbps: None,
            rows_vec: false,
            ..Default::default()
        };
        let find_cfg = |sym: &str| match &specs
            .iter()
            .find(|s| s.symbol == sym)
            .unwrap_or_else(|| panic!("rocm catalog missing `{sym}`"))
            .impl_
        {
            KernelImpl::PoemConfigure(cfg) => cfg,
            _ => panic!("`{sym}` must be PoemConfigure"),
        };

        let mut entries: BTreeSet<String> = BTreeSet::new();

        // 1. Collect every `pie_skinny_norm_bf16` / `pie_skinny_bf16` instantiation
        //    selectable by `kernels/rocm/linear/linear.poem` across catalog decode shapes.
        let norm_mm_cfg = find_cfg("fused.residual_add_rmsnorm_matmul");
        let norm_mlp_cfg = find_cfg("fused.residual_add_rmsnorm_matmul_swiglu_matmul");
        let prenorm_mlp_cfg = find_cfg("fused.rmsnorm_residual_add_rmsnorm_matmul_glu_matmul");
        let plain_mlp_cfg = find_cfg("fused.matmul_swiglu_matmul");

        let proj_shapes: &[(u32, u32)] = &[
            (1024, 4096),
            (1024, 151_936),
            (1024, 248_320),
            (1536, 2048),
            (4096, 6144),
        ];
        for &m in &[1u32, 2, 3, 4, 5, 8, 16] {
            for &(k, n) in proj_shapes {
                let mut call = CallSnapshot {
                    symbol: "fused.residual_add_rmsnorm_matmul".to_owned(),
                    bucket_rows: m,
                    ..Default::default()
                };
                for (slot, cols) in [
                    ("x", k),
                    ("y", k),
                    ("weight", k),
                    ("w", k),
                    ("y_out", k),
                    ("out", k),
                    ("z", n),
                ] {
                    call.dtypes.insert(slot.into(), Dtype::Bf16);
                    call.cols.insert(slot.into(), cols);
                }
                call.attrs.insert("plus_one".into(), BoundAttr::Bool(false));
                call.attrs.insert("eps".into(), BoundAttr::F32(1e-6));
                if let Some(plan) =
                    eval_configure_variants(norm_mm_cfg, &call, &mi300x).expect("norm_mm configure")
                {
                    for op in &plan.passes {
                        if let poem_ir::PassOp::Launch(p) = op {
                            entries.insert(p.entry.clone());
                        }
                    }
                }
            }
        }

        let mlp_shapes: &[(u32, u32, u32)] = &[
            (1024, 3072, 1024),
            (1024, 3584, 1024),
            (1536, 6144, 1536),
            (4096, 14_336, 4096),
        ];
        for &m in &[1u32, 2, 3, 4, 5, 8] {
            for &(k, inter, n) in mlp_shapes {
                let mut ncall = CallSnapshot {
                    symbol: "fused.residual_add_rmsnorm_matmul_swiglu_matmul".to_owned(),
                    bucket_rows: m,
                    ..Default::default()
                };
                for (slot, cols) in [
                    ("x", k),
                    ("y", k),
                    ("weight", k),
                    ("gate_up", k),
                    ("down", inter),
                    ("y_out", k),
                    ("out", k),
                    ("z", n),
                ] {
                    ncall.dtypes.insert(slot.into(), Dtype::Bf16);
                    ncall.cols.insert(slot.into(), cols);
                }
                ncall
                    .attrs
                    .insert("plus_one".into(), BoundAttr::Bool(false));
                ncall.attrs.insert("eps".into(), BoundAttr::F32(1e-6));
                ncall
                    .attrs
                    .insert("intermediate".into(), BoundAttr::U32(inter));
                if let Some(plan) = eval_configure_variants(norm_mlp_cfg, &ncall, &mi300x)
                    .expect("norm_mlp configure")
                {
                    for op in &plan.passes {
                        if let poem_ir::PassOp::Launch(p) = op {
                            entries.insert(p.entry.clone());
                        }
                    }
                }

                let mut pcall = CallSnapshot {
                    symbol: "fused.matmul_swiglu_matmul".to_owned(),
                    bucket_rows: m,
                    ..Default::default()
                };
                for (slot, cols) in [("act", k), ("gate_up", k), ("down", inter), ("y", n)] {
                    pcall.dtypes.insert(slot.into(), Dtype::Bf16);
                    pcall.cols.insert(slot.into(), cols);
                }
                pcall
                    .attrs
                    .insert("intermediate".into(), BoundAttr::U32(inter));
                if let Some(plan) = eval_configure_variants(plain_mlp_cfg, &pcall, &mi300x)
                    .expect("plain_mlp configure")
                {
                    for op in &plan.passes {
                        if let poem_ir::PassOp::Launch(p) = op {
                            entries.insert(p.entry.clone());
                        }
                    }
                }
            }
        }

        // Gemma 4's decode GEGLU gate_up (`fused.matmul_glu` geglu_tanh) and
        // its soft-capped lm_head (`fused.matmul_softcap`) on the skinny
        // kernels' epilogues, as main's gemv.rs routed them: the diagonal
        // kernel to four rows, the whole-product kernel to eight.
        let geglu_cfg = find_cfg("fused.matmul_glu");
        let softcap_cfg = find_cfg("fused.matmul_softcap");
        let mut gemma: BTreeSet<String> = BTreeSet::new();
        for &m in &[1u32, 2, 3, 4, 5, 6, 7, 8] {
            for &(k, inter) in &[(2560u32, 10_240u32), (1536, 6144)] {
                let mut call = CallSnapshot {
                    symbol: "fused.matmul_glu".to_owned(),
                    bucket_rows: m,
                    ..Default::default()
                };
                for (slot, cols) in [("act", k), ("w", k), ("y", inter)] {
                    call.dtypes.insert(slot.into(), Dtype::Bf16);
                    call.cols.insert(slot.into(), cols);
                }
                let plan =
                    eval_configure_variants(geglu_cfg, &call, &mi300x).expect("geglu configure");
                assert!(
                    plan.is_some(),
                    "the GEGLU skinny serves one to eight rows: m={m}"
                );
                for op in plan.iter().flat_map(|plan| &plan.passes) {
                    if let poem_ir::PassOp::Launch(p) = op {
                        gemma.insert(p.entry.clone());
                    }
                }
            }
            let mut call = CallSnapshot {
                symbol: "fused.matmul_softcap".to_owned(),
                bucket_rows: m,
                ..Default::default()
            };
            for (slot, cols) in [("act", 2560u32), ("w", 2560), ("y_out", 262_144)] {
                call.dtypes.insert(slot.into(), Dtype::Bf16);
                call.cols.insert(slot.into(), cols);
            }
            call.attrs.insert("cap".into(), BoundAttr::F32(30.0));
            let plan = eval_configure_variants(softcap_cfg, &call, &mi300x)
                .expect("softcap configure")
                .expect("the soft-capped lm_head is always served");
            let skinny = plan.passes.iter().any(|op| {
                matches!(op, poem_ir::PassOp::Launch(p) if p.entry.starts_with("::pie::linear::pie_skinny_bf16<")
                    || p.entry.starts_with("::pie::linear::pie_skinny4_bf16<"))
            });
            assert!(
                skinny,
                "decode lm_head softcap on the skinny kernels: m={m}"
            );
            for op in &plan.passes {
                if let poem_ir::PassOp::Launch(p) = op
                    && skinny
                {
                    gemma.insert(p.entry.clone());
                }
            }
        }
        assert!(
            gemma.contains("::pie::linear::pie_skinny_bf16<1, 2, 1, 2, false>")
                && gemma.contains("::pie::linear::pie_skinny_bf16<1, 4, 1, 3, false>")
                && gemma.contains("::pie::linear::pie_skinny4_bf16<8, 1, 2, 2, false, 1>")
                && gemma.contains("::pie::linear::pie_skinny4_bf16<8, 1, 4, 3, false, 1>"),
            "Gemma 4 decode takes main's skinny_bf16<1,2,1,2> / <1,4,1,3> and skinny4_bf16<8,1,2,2> / <8,1,4,3> plans: {gemma:?}"
        );
        // Gemma 4's normed GEGLU MLP past four rows (K 2560, past the
        // turned kernel's 2048): the gate_up on the normed whole-product
        // kernel, as main's quad route ran it; behind its post-norm residual
        // (the fused sublayer norm), on the kernel that stages that norm too.
        for (&m, pre) in [1u32, 2, 3, 5, 6, 7, 8]
            .iter()
            .flat_map(|m| [(m, false), (m, true)])
        {
            let (k, inter, n) = (2560u32, 10_240u32, 2560u32);
            // Past four rows the sublayer norm's rows norm in their own
            // pass ahead of the plain whole-product skinny.
            let (symbol, cfg, kernel) = match (pre, m > 4) {
                (true, true) => (
                    "fused.rmsnorm_residual_add_rmsnorm_matmul_glu_matmul",
                    prenorm_mlp_cfg,
                    "pie_prenorm_rows_bf16",
                ),
                (true, false) => (
                    "fused.rmsnorm_residual_add_rmsnorm_matmul_glu_matmul",
                    prenorm_mlp_cfg,
                    "pie_skinny_prenorm_bf16",
                ),
                (false, true) => (
                    "fused.residual_add_rmsnorm_matmul_swiglu_matmul",
                    norm_mlp_cfg,
                    "pie_skinny4_norm_bf16",
                ),
                (false, false) => (
                    "fused.residual_add_rmsnorm_matmul_swiglu_matmul",
                    norm_mlp_cfg,
                    "pie_skinny_norm_bf16",
                ),
            };
            let mut call = CallSnapshot {
                symbol: symbol.to_owned(),
                bucket_rows: m,
                ..Default::default()
            };
            let pre_slots: &[(&str, u32)] = if pre {
                &[("pre_weight", k), ("t", k)]
            } else {
                &[]
            };
            for &(slot, cols) in [
                ("x", k),
                ("y", k),
                ("weight", k),
                ("gate_up", k),
                ("down", inter),
                ("y_out", k),
                ("out", k),
                ("z", n),
            ]
            .iter()
            .chain(pre_slots)
            {
                call.dtypes.insert(slot.into(), Dtype::Bf16);
                call.cols.insert(slot.into(), cols);
            }
            if pre {
                call.attrs.insert("pre_eps".into(), BoundAttr::F32(1e-6));
            }
            call.attrs.insert("plus_one".into(), BoundAttr::Bool(false));
            call.attrs.insert("eps".into(), BoundAttr::F32(1e-6));
            call.attrs
                .insert("intermediate".into(), BoundAttr::U32(inter));
            call.attrs
                .insert("act".into(), BoundAttr::Str("geglu_tanh".into()));
            let plan = eval_configure_variants(cfg, &call, &mi300x)
                .expect("gemma norm_mlp configure")
                .unwrap_or_else(|| panic!("Gemma 4's normed GEGLU MLP serves {m} rows"));
            let poem_ir::PassOp::Launch(first) = &plan.passes[0] else {
                panic!("Gemma 4 GEGLU gate_up at {m} rows is a launch");
            };
            let first = first.entry.clone();
            if m > 4 && pre {
                assert_eq!(
                    first, "::pie::linear::pie_prenorm_rows_bf16<512, 1>",
                    "Gemma 4 post-norm residual rows at {m} rows"
                );
                let Some(poem_ir::PassOp::Launch(gate_up)) = plan.passes.get(1) else {
                    panic!("Gemma 4 GEGLU gate_up at {m} rows is a launch");
                };
                assert_eq!(
                    gate_up.entry,
                    format!("::pie::linear::pie_skinny4_bf16<{m}, 1, 2, 2, false, 1>"),
                    "Gemma 4 GEGLU gate_up at {m} rows behind its post-norm residual"
                );
                assert!(
                    matches!(plan.passes.get(2), Some(poem_ir::PassOp::BlasGemm(_))),
                    "Gemma 4 down at {m} rows on hipBLASLt"
                );
            } else if m > 4 {
                assert_eq!(
                    first,
                    format!("::pie::linear::{kernel}<{m}, 1, 2, 2, 1>"),
                    "Gemma 4 GEGLU gate_up at {m} rows ({symbol})"
                );
                assert!(
                    matches!(plan.passes.get(1), Some(poem_ir::PassOp::BlasGemm(_))),
                    "Gemma 4 down at {m} rows on hipBLASLt"
                );
            } else {
                assert!(
                    first.starts_with(&format!("::pie::linear::{kernel}<{m}, ")),
                    "Gemma 4 GEGLU gate_up at {m} rows ({symbol}): {first}"
                );
            }
            for op in &plan.passes {
                if let poem_ir::PassOp::Launch(p) = op {
                    gemma.insert(p.entry.clone());
                }
            }
        }
        entries.extend(gemma);

        // 2. Collect `skinny_bf16` instantiations selected by `kernels_rocm/linear/gemv.rs`,
        //    explicitly exercising Qwen3-0.6B `lm_head` (N=151936, K=1024 -> `<1,4,1,0,false,false>`).
        let mut skinny_bf16_entries: BTreeSet<String> = BTreeSet::new();
        for &m in &[1u32, 2, 3, 4] {
            for &(rows, k, swiglu) in &[
                (1024u32, 1024u32, false),
                (4096, 1024, false),
                (151_936, 1024, false),
                (248_320, 1024, false),
                (6144, 1024, true),
                (28_672, 4096, true),
            ] {
                let plan =
                    crate::kernels_cuda::linear::gemv::skinny_plan(m, rows, k, swiglu, 3, 304);
                if !plan.quad {
                    let wr = if swiglu { 2 * plan.yt } else { plan.yt };
                    let est_regs = 4 * (m * wr + (wr + m) * plan.unrl);
                    assert!(
                        est_regs <= 112,
                        "skinny_plan exceeded register budget: m={m} rows={rows} k={k} -> {plan:?} ({est_regs} regs)"
                    );
                    let epi = if swiglu { 1 } else { 0 };
                    skinny_bf16_entries.insert(format!(
                        "::pie::linear::skinny_bf16<{m}, {}, {}, {epi}, {}, false>",
                        plan.yt, plan.unrl, plan.act_global
                    ));
                    if !plan.act_global {
                        skinny_bf16_entries.insert(format!(
                            "::pie::linear::skinny_bf16<{m}, {}, {}, {epi}, false, true>",
                            plan.yt, plan.unrl
                        ));
                    }
                }
            }
        }
        assert!(
            skinny_bf16_entries.contains("::pie::linear::skinny_bf16<1, 4, 1, 0, false, false>"),
            "Qwen3-0.6B lm_head instantiation `<1, 4, 1, 0, false, false>` must be in test set"
        );
        assert!(
            !entries.is_empty(),
            "linear.poem must select at least one skinny entry"
        );
        assert!(
            entries.contains("::pie::linear::pie_skinnyt_bf16<8, 1, 4, 0, true>")
                && entries.contains("::pie::linear::pie_skinnyt_bf16<8, 1, 4, 1, true>"),
            "Qwen3-0.6B M=8 decode must take the turned kernel's norm/SwiGLU folds: {entries:?}"
        );
        // A device whose measured launch is too cheap for the redundant reads
        // (`dev.launch_ns` / `dev.cached_gbps`) keeps the norm apart.
        {
            let cheap_launch = DevSnapshot {
                launch_ns: Some(1),
                cached_gbps: Some(1.0),
                rows_vec: false,
                ..mi300x.clone()
            };
            let mut call = CallSnapshot {
                symbol: "fused.residual_add_rmsnorm_matmul".to_owned(),
                bucket_rows: 8,
                ..Default::default()
            };
            for (slot, cols) in [
                ("x", 1024),
                ("y", 1024),
                ("weight", 1024),
                ("w", 1024),
                ("y_out", 1024),
                ("out", 1024),
                ("z", 4096),
            ] {
                call.dtypes.insert(slot.into(), Dtype::Bf16);
                call.cols.insert(slot.into(), cols);
            }
            call.attrs.insert("eps".into(), BoundAttr::F32(1e-6));
            assert!(
                eval_configure_variants(norm_mm_cfg, &call, &cheap_launch)
                    .expect("norm_mm configure")
                    .is_none(),
                "a fold that does not pay at the device's measured rates must decline"
            );
        }

        // 3. When `hipcc` is installed (e.g. on ROCm hosts), compile every collected
        //    instantiation for `gfx942` with `-Rpass-analysis=kernel-resource-usage` and
        //    assert `ScratchSize [bytes/lane]: 0` across every kernel.
        let Ok(ver) = Command::new("hipcc").arg("--version").output() else {
            return;
        };
        if !ver.status.success() {
            return;
        }
        let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .expect("workspace root")
            .to_path_buf();
        let rocm_inc = repo_root.join("kernels").join("rocm");
        let mut src = String::from("#include \"linear/gemv.hip\"\n");
        for sym in &skinny_bf16_entries {
            src.push_str(&format!(
                "template __global__ void {sym}(const ::pie::bf16* __restrict__, const ::pie::bf16* __restrict__, ::pie::bf16* __restrict__, int, int, int, float, const ::pie::linear::SkinnyNorm);\n"
            ));
        }
        for sym in &entries {
            if sym.starts_with("::pie::linear::pie_skinny_norm_bf16<")
                || sym.starts_with("::pie::linear::pie_skinny4_norm_bf16<")
            {
                src.push_str(&format!(
                    "template __global__ void {sym}(const ::pie::bf16* __restrict__, const ::pie::bf16* __restrict__, const ::pie::bf16* __restrict__, const ::pie::bf16* __restrict__, ::pie::bf16* __restrict__, ::pie::bf16* __restrict__, ::pie::bf16* __restrict__, const ::pie::u32* __restrict__, ::pie::u32, int, int, int, float, int, int);\n"
                ));
            } else if sym.starts_with("::pie::linear::pie_prenorm_rows_bf16<") {
                src.push_str(&format!(
                    "template __global__ void {sym}(const ::pie::bf16* __restrict__, const ::pie::bf16* __restrict__, const ::pie::bf16* __restrict__, const ::pie::bf16* __restrict__, ::pie::bf16* __restrict__, ::pie::bf16* __restrict__, ::pie::bf16* __restrict__, ::pie::bf16* __restrict__, const ::pie::u32* __restrict__, ::pie::u32, int, float, int, float, int);\n"
                ));
            } else if sym.starts_with("::pie::linear::pie_skinny_prenorm_bf16<") {
                src.push_str(&format!(
                    "template __global__ void {sym}(const ::pie::bf16* __restrict__, const ::pie::bf16* __restrict__, const ::pie::bf16* __restrict__, const ::pie::bf16* __restrict__, const ::pie::bf16* __restrict__, ::pie::bf16* __restrict__, ::pie::bf16* __restrict__, ::pie::bf16* __restrict__, ::pie::bf16* __restrict__, const ::pie::u32* __restrict__, ::pie::u32, int, int, int, float, int, float, int, int);\n"
                ));
            } else if sym.starts_with("::pie::linear::pie_skinnyt_bf16<") {
                src.push_str(&format!(
                    "template __global__ void {sym}(const ::pie::bf16* __restrict__, const ::pie::bf16* __restrict__, const ::pie::bf16* __restrict__, const ::pie::bf16* __restrict__, const ::pie::bf16* __restrict__, ::pie::bf16* __restrict__, ::pie::bf16* __restrict__, ::pie::bf16* __restrict__, const ::pie::u32* __restrict__, ::pie::u32, int, int, float, float, int, int, int);\n"
                ));
            } else if sym.starts_with("::pie::linear::pie_skinny_bf16<")
                || sym.starts_with("::pie::linear::pie_skinny4_bf16<")
            {
                src.push_str(&format!(
                    "template __global__ void {sym}(const ::pie::bf16* __restrict__, const ::pie::bf16* __restrict__, ::pie::bf16* __restrict__, const ::pie::u32* __restrict__, ::pie::u32, int, int, int, float, int, int);\n"
                ));
            }
        }
        let stamp = std::process::id();
        let hip_path = std::env::temp_dir().join(format!("pie_rocm_skinny_probe_{stamp}.hip"));
        let obj_path = std::env::temp_dir().join(format!("pie_rocm_skinny_probe_{stamp}.o"));
        std::fs::write(&hip_path, &src).expect("write temp hip TU");
        let out = Command::new("hipcc")
            .args([
                "-c",
                "--offload-arch=gfx942",
                "-O3",
                "-Rpass-analysis=kernel-resource-usage",
                // The runtime JIT supplies the HIP runtime header
                // (prim/device.hip); an offline probe must include it.
                "-include",
                "hip/hip_runtime.h",
            ])
            .arg("-I")
            .arg(&rocm_inc)
            .arg(&hip_path)
            .arg("-o")
            .arg(&obj_path)
            .output()
            .expect("invoke hipcc");
        let _ = std::fs::remove_file(&hip_path);
        let _ = std::fs::remove_file(&obj_path);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.success(),
            "hipcc failed compiling ROCm skinny instantiations:\n{stderr}"
        );
        let mut saw_scratch_report = false;
        let mut spills: Vec<String> = Vec::new();
        let mut function = "";
        for line in stderr.lines() {
            if line.contains("Function Name:") {
                function = line;
            }
            // hipcc prints "ScratchSize [bytes/lane]: 0".
            if let Some(rest) = line
                .split_once("ScratchSize")
                .and_then(|(_, tail)| tail.split_once(':'))
                .map(|(_, rest)| rest)
            {
                saw_scratch_report = true;
                let bytes: u64 = rest
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(u64::MAX);
                if bytes > 0 {
                    spills.push(format!("{function}\n{line}"));
                }
            }
        }
        assert!(
            saw_scratch_report,
            "expected hipcc -Rpass-analysis=kernel-resource-usage ScratchSize diagnostics:\n{stderr}"
        );
        assert!(
            spills.is_empty(),
            "ROCm skinny instantiations spilled to scratch on gfx942:\n{}",
            spills.join("\n")
        );
    }
}

#[cfg(all(test, feature = "rocm", feature = "probe"))]
mod rocm_primitive_manifest_tests {
    use super::join_kernel_source;
    use dtype::Dtype;
    use poem::star::pattern::{CallSnapshot, DevSnapshot, eval_configure_variants};
    use poem_ir::{BoundAttr, KernelImpl, PassOp};

    fn mi300x() -> DevSnapshot {
        DevSnapshot {
            target: "rocm".to_owned(),
            sm_major: 9,
            sm_minor: 4,
            sm_count: 304,
            max_smem: 65536,
            max_smem_optin: 65536,
            ipc_p2p: false,
            max_storage_buffers: 16,
            launch_ns: None,
            cached_gbps: None,
            rows_vec: false,
            ..Default::default()
        }
    }

    fn set_slot(call: &mut CallSnapshot, name: &str, dt: Dtype, rows: u32, cols: u32) {
        call.dtypes.insert(name.into(), dt);
        call.rows.insert(name.into(), rows);
        call.cols.insert(name.into(), cols);
    }

    fn eval_and_verify(
        specs: &[poem_ir::KernelSpec],
        dev: &DevSnapshot,
        symbol: &str,
        call: &CallSnapshot,
        expect_zero_scratch: bool,
    ) -> poem_ir::ConcreteLaunchPlan {
        let matching: Vec<_> = specs.iter().filter(|s| s.symbol == symbol).collect();
        assert!(
            !matching.is_empty(),
            "rocm builtin catalog missing `{symbol}`"
        );
        for spec in &matching {
            let KernelImpl::PoemConfigure(cfg) = &spec.impl_ else {
                continue;
            };
            if let Some(plan) = eval_configure_variants(cfg, call, dev)
                .unwrap_or_else(|e| panic!("configure `{symbol}` errored: {e}"))
            {
                assert!(
                    !plan.passes.is_empty(),
                    "`{symbol}` returned empty pass list"
                );
                if expect_zero_scratch {
                    assert_eq!(
                        plan.scratch_bytes, 0,
                        "`{symbol}` unexpectedly requested {} bytes of scratch",
                        plan.scratch_bytes
                    );
                }
                for op in &plan.passes {
                    if let PassOp::Launch(p) = op {
                        assert!(
                            p.grid[0] > 0 && p.block[0] > 0,
                            "`{symbol}` zero grid/block"
                        );
                        let rel = join_kernel_source(&cfg.base_dir, &p.source);
                        let stripped = rel.strip_prefix("rocm/").unwrap_or(&rel);
                        assert!(
                            crate::kernels_cuda::source::text_of(stripped).is_some(),
                            "`{symbol}` launch source `{}` (resolved `{stripped}`) missing from ROCm kernel library",
                            p.source
                        );
                    }
                }
                return plan;
            }
        }
        panic!("rocm configure unexpectedly declined `{symbol}` for {call:?}");
    }

    #[test]
    fn rocm_sampling_and_elemwise_primitives_resolve_and_configure() {
        let specs = poem_compiler::kernels::builtin_specs("rocm");
        let dev = mi300x();

        // sampling.argmax
        let mut c = CallSnapshot {
            symbol: "sampling.argmax".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut c, "x", Dtype::Bf16, 16, 32768);
        set_slot(&mut c, "y", Dtype::I32, 16, 4);
        c.attrs.insert("column".into(), BoundAttr::U32(0));
        eval_and_verify(specs, &dev, "sampling.argmax", &c, true);

        // sampling.top_k
        let mut c = CallSnapshot {
            symbol: "sampling.top_k".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut c, "x", Dtype::Bf16, 16, 32768);
        set_slot(&mut c, "values", Dtype::F32, 16, 8);
        set_slot(&mut c, "indices", Dtype::I32, 16, 8);
        c.attrs.insert("k".into(), BoundAttr::U32(8));
        eval_and_verify(specs, &dev, "sampling.top_k", &c, true);

        // sampling.selector_walk
        let mut c = CallSnapshot {
            symbol: "sampling.selector_walk".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut c, "cand", Dtype::I32, 16, 8);
        set_slot(&mut c, "unary", Dtype::F32, 16, 8);
        set_slot(&mut c, "hp", Dtype::Bf16, 16, 64);
        set_slot(&mut c, "tokens", Dtype::I32, 16, 1);
        set_slot(&mut c, "pred", Dtype::Bf16, 128, 64);
        set_slot(&mut c, "succ", Dtype::Bf16, 128, 64);
        set_slot(&mut c, "picks", Dtype::I32, 16, 1);
        c.attrs.insert("first".into(), BoundAttr::U32(1));
        c.attrs.insert("lanes".into(), BoundAttr::U32(4));
        eval_and_verify(specs, &dev, "sampling.selector_walk", &c, true);

        // elemwise.unary
        let mut c = CallSnapshot {
            symbol: "elemwise.unary".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut c, "x", Dtype::Bf16, 16, 1024);
        set_slot(&mut c, "y", Dtype::Bf16, 16, 1024);
        c.attrs.insert("op".into(), BoundAttr::Str("silu".into()));
        c.attrs.insert("fan".into(), BoundAttr::U32(1));
        eval_and_verify(specs, &dev, "elemwise.unary", &c, true);

        // elemwise.binary
        let mut c = CallSnapshot {
            symbol: "elemwise.binary".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut c, "x", Dtype::Bf16, 16, 1024);
        set_slot(&mut c, "y", Dtype::Bf16, 16, 1024);
        set_slot(&mut c, "z", Dtype::Bf16, 16, 1024);
        c.attrs.insert("op".into(), BoundAttr::Str("add".into()));
        eval_and_verify(specs, &dev, "elemwise.binary", &c, true);

        // elemwise.cast (bf16->bf16, f32->bf16, bf16->f32)
        for (src_dt, dst_dt) in [
            (Dtype::Bf16, Dtype::Bf16),
            (Dtype::F32, Dtype::Bf16),
            (Dtype::Bf16, Dtype::F32),
        ] {
            let mut c = CallSnapshot {
                symbol: "elemwise.cast".into(),
                bucket_rows: 16,
                ..Default::default()
            };
            set_slot(&mut c, "x", src_dt, 16, 128);
            set_slot(&mut c, "y", dst_dt, 16, 128);
            c.attrs.insert("aligned16".into(), BoundAttr::Bool(true));
            eval_and_verify(specs, &dev, "elemwise.cast", &c, true);
        }

        // elemwise.rope across all modes
        for mode in [
            "full",
            "partial",
            "mrope_interleaved",
            "mrope_blocked",
            "mrope_split",
            "mrope_sections",
            "last",
            "yarn",
        ] {
            let mut c = CallSnapshot {
                symbol: "elemwise.rope".into(),
                bucket_rows: 16,
                ..Default::default()
            };
            set_slot(&mut c, "q", Dtype::Bf16, 16, 256);
            if mode != "last" {
                set_slot(&mut c, "k", Dtype::Bf16, 16, 128);
                set_slot(&mut c, "k_out", Dtype::Bf16, 16, 128);
            }
            let pos_cols = if mode.starts_with("mrope") { 3 } else { 1 };
            set_slot(&mut c, "positions", Dtype::I32, 16, pos_cols);
            set_slot(&mut c, "q_out", Dtype::Bf16, 16, 256);
            c.attrs.insert("mode".into(), BoundAttr::Str(mode.into()));
            c.attrs.insert("head_dim".into(), BoundAttr::U32(64));
            c.attrs.insert("rotary_dim".into(), BoundAttr::U32(64));
            c.attrs.insert("span".into(), BoundAttr::U32(32));
            c.attrs.insert("theta".into(), BoundAttr::F32(10000.0));
            c.attrs.insert("interleaved".into(), BoundAttr::Bool(false));
            c.attrs.insert("inverse".into(), BoundAttr::Bool(false));
            c.attrs.insert("s0".into(), BoundAttr::U32(16));
            c.attrs.insert("s1".into(), BoundAttr::U32(8));
            c.attrs.insert("s2".into(), BoundAttr::U32(8));
            c.attrs.insert("factor".into(), BoundAttr::F32(2.0));
            c.attrs.insert("low_dim".into(), BoundAttr::F32(4.0));
            c.attrs.insert("high_dim".into(), BoundAttr::F32(16.0));
            c.attrs
                .insert("attention_factor".into(), BoundAttr::F32(1.0));
            c.attrs.insert("aligned16".into(), BoundAttr::Bool(true));
            eval_and_verify(specs, &dev, "elemwise.rope", &c, true);
        }

        // elemwise.rope_axes
        let mut c = CallSnapshot {
            symbol: "elemwise.rope_axes".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut c, "x", Dtype::Bf16, 16, 128);
        set_slot(&mut c, "positions", Dtype::F32, 16, 2);
        set_slot(&mut c, "y", Dtype::Bf16, 16, 128);
        c.attrs.insert("d0".into(), BoundAttr::U32(32));
        c.attrs.insert("d1".into(), BoundAttr::U32(32));
        c.attrs.insert("d2".into(), BoundAttr::U32(0));
        c.attrs.insert("d3".into(), BoundAttr::U32(0));
        c.attrs.insert("t0".into(), BoundAttr::F32(10000.0));
        c.attrs.insert("t1".into(), BoundAttr::F32(10000.0));
        c.attrs.insert("t2".into(), BoundAttr::F32(10000.0));
        c.attrs.insert("t3".into(), BoundAttr::F32(10000.0));
        c.attrs.insert("form".into(), BoundAttr::U32(0));
        c.attrs.insert("rotary_dim".into(), BoundAttr::U32(64));
        c.attrs.insert("head_dim".into(), BoundAttr::U32(64));
        eval_and_verify(specs, &dev, "elemwise.rope_axes", &c, true);

        // elemwise.relative_bucket_bias
        let mut c = CallSnapshot {
            symbol: "elemwise.relative_bucket_bias".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut c, "embedding", Dtype::Bf16, 32, 8);
        set_slot(&mut c, "y", Dtype::F32, 8, 31);
        c.attrs.insert("max_len".into(), BoundAttr::U32(16));
        c.attrs.insert("num_buckets".into(), BoundAttr::U32(32));
        c.attrs
            .insert("bidirectional".into(), BoundAttr::Bool(true));
        c.attrs
            .insert("log_ratio".into(), BoundAttr::F32(2.7725887));
        eval_and_verify(specs, &dev, "elemwise.relative_bucket_bias", &c, true);
    }

    #[test]
    fn rocm_gather_and_conv_primitives_resolve_and_configure() {
        let specs = poem_compiler::kernels::builtin_specs("rocm");
        let dev = mi300x();

        // gather.split_heads (both equal and unequal/MLA)
        for (l_w, r_w) in [(64u32, 64u32), (128, 64)] {
            let mut c = CallSnapshot {
                symbol: "gather.split_heads".into(),
                bucket_rows: 16,
                ..Default::default()
            };
            set_slot(&mut c, "x", Dtype::Bf16, 16, 8 * (l_w + r_w));
            set_slot(&mut c, "left", Dtype::Bf16, 16, 8 * l_w);
            set_slot(&mut c, "right", Dtype::Bf16, 16, 8 * r_w);
            c.attrs.insert("heads".into(), BoundAttr::U32(8));
            c.attrs.insert("left_dim".into(), BoundAttr::U32(l_w));
            c.attrs.insert("right_dim".into(), BoundAttr::U32(r_w));
            c.attrs.insert("aligned16".into(), BoundAttr::Bool(true));
            eval_and_verify(specs, &dev, "gather.split_heads", &c, true);
        }

        // gather.split_cols
        let mut c = CallSnapshot {
            symbol: "gather.split_cols".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut c, "x", Dtype::Bf16, 16, 384);
        set_slot(&mut c, "o0", Dtype::Bf16, 16, 128);
        set_slot(&mut c, "o1", Dtype::Bf16, 16, 128);
        set_slot(&mut c, "o2", Dtype::Bf16, 16, 128);
        c.attrs.insert("aligned16".into(), BoundAttr::Bool(true));
        eval_and_verify(specs, &dev, "gather.split_cols", &c, true);

        // gather.split_qkv_padded
        let mut c = CallSnapshot {
            symbol: "gather.split_qkv_padded".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut c, "packed", Dtype::Bf16, 16, 256);
        set_slot(&mut c, "q", Dtype::Bf16, 16, 256);
        set_slot(&mut c, "k", Dtype::Bf16, 16, 128);
        set_slot(&mut c, "v", Dtype::Bf16, 16, 128);
        c.attrs.insert("q_heads".into(), BoundAttr::U32(2));
        c.attrs.insert("kv_heads".into(), BoundAttr::U32(1));
        c.attrs.insert("qk_width".into(), BoundAttr::U32(64));
        c.attrs.insert("v_width".into(), BoundAttr::U32(64));
        c.attrs.insert("head_dim".into(), BoundAttr::U32(128));
        c.attrs.insert("aligned16".into(), BoundAttr::Bool(true));
        eval_and_verify(specs, &dev, "gather.split_qkv_padded", &c, true);

        // gather.concat_cols
        let mut c = CallSnapshot {
            symbol: "gather.concat_cols".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut c, "x0", Dtype::Bf16, 16, 64);
        set_slot(&mut c, "x1", Dtype::Bf16, 16, 64);
        set_slot(&mut c, "y", Dtype::Bf16, 16, 128);
        c.attrs.insert("repeat".into(), BoundAttr::U32(0));
        c.attrs.insert("base_byte_off".into(), BoundAttr::U32(0));
        c.attrs.insert("align_mask".into(), BoundAttr::U32(3));
        eval_and_verify(specs, &dev, "gather.concat_cols", &c, true);

        // gather.rows / slice / transpose / scatter_live_rows / pack / unpack
        let mut c = CallSnapshot {
            symbol: "gather.rows".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut c, "x", Dtype::Bf16, 32, 128);
        set_slot(&mut c, "rows", Dtype::I32, 16, 1);
        set_slot(&mut c, "y", Dtype::Bf16, 16, 128);
        c.attrs.insert("wide_x".into(), BoundAttr::Bool(false));
        c.attrs.insert("aligned16".into(), BoundAttr::Bool(true));
        c.attrs.insert("aligned4".into(), BoundAttr::Bool(true));
        eval_and_verify(specs, &dev, "gather.rows", &c, true);

        let mut c = CallSnapshot {
            symbol: "gather.slice".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut c, "x", Dtype::Bf16, 16, 128);
        set_slot(&mut c, "y", Dtype::Bf16, 16, 64);
        c.attrs.insert("offset".into(), BoundAttr::U32(0));
        c.attrs.insert("width".into(), BoundAttr::U32(64));
        eval_and_verify(specs, &dev, "gather.slice", &c, true);

        let mut c = CallSnapshot {
            symbol: "gather.transpose".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut c, "x", Dtype::Bf16, 16, 128);
        set_slot(&mut c, "y", Dtype::Bf16, 16, 128);
        for (k, v) in [
            ("d0", 1i32),
            ("d1", 1),
            ("d2", 8),
            ("d3", 16),
            ("s0", 0),
            ("s1", 0),
            ("s2", 1),
            ("s3", 8),
        ] {
            c.attrs.insert(k.into(), BoundAttr::I32(v));
        }
        eval_and_verify(specs, &dev, "gather.transpose", &c, true);

        let mut c = CallSnapshot {
            symbol: "gather.scatter_live_rows".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut c, "src", Dtype::Bf16, 16, 128);
        set_slot(&mut c, "routes", Dtype::I32, 16, 1);
        set_slot(&mut c, "y", Dtype::Bf16, 32, 128);
        eval_and_verify(specs, &dev, "gather.scatter_live_rows", &c, true);

        let mut c = CallSnapshot {
            symbol: "gather.pack_rows".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut c, "x", Dtype::Bf16, 32, 128);
        set_slot(&mut c, "perm", Dtype::I32, 16, 1);
        set_slot(&mut c, "y", Dtype::Bf16, 16, 128);
        c.attrs.insert("aligned16".into(), BoundAttr::Bool(true));
        c.attrs.insert("aligned4".into(), BoundAttr::Bool(true));
        eval_and_verify(specs, &dev, "gather.pack_rows", &c, true);

        let mut c = CallSnapshot {
            symbol: "gather.unpack_rows".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut c, "x", Dtype::Bf16, 16, 128);
        set_slot(&mut c, "perm", Dtype::I32, 16, 1);
        set_slot(&mut c, "y", Dtype::Bf16, 32, 128);
        c.attrs.insert("aligned16".into(), BoundAttr::Bool(true));
        c.attrs.insert("aligned4".into(), BoundAttr::Bool(true));
        eval_and_verify(specs, &dev, "gather.unpack_rows", &c, true);

        // gather.group_rows / group_first / pool_rows / merge_rows / pixels / grid_taps / embed / ngram_ids
        let mut c = CallSnapshot {
            symbol: "gather.group_rows".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut c, "csr", Dtype::I32, 5, 1);
        set_slot(&mut c, "groups", Dtype::I32, 4, 1);
        set_slot(&mut c, "lanes", Dtype::I32, 16, 1);
        set_slot(&mut c, "y", Dtype::F32, 16, 1);
        eval_and_verify(specs, &dev, "gather.group_rows", &c, true);

        let mut c = CallSnapshot {
            symbol: "gather.group_first".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut c, "x", Dtype::F32, 8, 4);
        set_slot(&mut c, "csr", Dtype::I32, 5, 1);
        set_slot(&mut c, "groups", Dtype::I32, 4, 1);
        set_slot(&mut c, "lanes", Dtype::I32, 16, 1);
        set_slot(&mut c, "y", Dtype::F32, 16, 4);
        eval_and_verify(specs, &dev, "gather.group_first", &c, true);

        let mut c = CallSnapshot {
            symbol: "gather.pool_rows".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut c, "x", Dtype::Bf16, 16, 128);
        set_slot(&mut c, "y", Dtype::Bf16, 4, 128);
        c.attrs.insert("side".into(), BoundAttr::U32(2));
        eval_and_verify(specs, &dev, "gather.pool_rows", &c, true);

        let mut c = CallSnapshot {
            symbol: "gather.merge_rows".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut c, "x", Dtype::Bf16, 16, 128);
        set_slot(&mut c, "y", Dtype::Bf16, 4, 512);
        c.attrs.insert("side".into(), BoundAttr::U32(2));
        eval_and_verify(specs, &dev, "gather.merge_rows", &c, true);

        let mut c = CallSnapshot {
            symbol: "gather.pixels".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut c, "x", Dtype::U8, 16, 12);
        set_slot(&mut c, "y", Dtype::Bf16, 16, 24);
        c.attrs.insert("patch".into(), BoundAttr::U32(2));
        c.attrs.insert("order".into(), BoundAttr::U32(0));
        c.attrs.insert("temporal".into(), BoundAttr::U32(2));
        c.attrs.insert("mean0".into(), BoundAttr::F32(0.5));
        c.attrs.insert("mean1".into(), BoundAttr::F32(0.5));
        c.attrs.insert("mean2".into(), BoundAttr::F32(0.5));
        c.attrs.insert("std0".into(), BoundAttr::F32(0.5));
        c.attrs.insert("std1".into(), BoundAttr::F32(0.5));
        c.attrs.insert("std2".into(), BoundAttr::F32(0.5));
        eval_and_verify(specs, &dev, "gather.pixels", &c, true);

        let mut c = CallSnapshot {
            symbol: "gather.grid_taps".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut c, "positions", Dtype::I32, 16, 3);
        set_slot(&mut c, "grids", Dtype::I32, 2, 3);
        set_slot(&mut c, "segments", Dtype::I32, 3, 1);
        set_slot(&mut c, "ids", Dtype::I32, 16, 4);
        set_slot(&mut c, "weights", Dtype::F32, 16, 4);
        c.attrs.insert("bilinear".into(), BoundAttr::Bool(true));
        c.attrs.insert("side".into(), BoundAttr::U32(16));
        eval_and_verify(specs, &dev, "gather.grid_taps", &c, true);

        let mut c = CallSnapshot {
            symbol: "gather.embed".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut c, "ids", Dtype::I32, 16, 1);
        set_slot(&mut c, "table", Dtype::Bf16, 128, 128);
        set_slot(&mut c, "y", Dtype::Bf16, 16, 128);
        c.attrs.insert("mode".into(), BoundAttr::U32(0));
        c.attrs.insert("vocab".into(), BoundAttr::U32(128));
        c.attrs.insert("concat".into(), BoundAttr::Bool(false));
        c.attrs.insert("aligned16".into(), BoundAttr::Bool(true));
        c.attrs.insert("vocab_offset".into(), BoundAttr::U32(0));
        c.attrs.insert("band".into(), BoundAttr::U32(0));
        c.attrs.insert("group".into(), BoundAttr::U32(0));
        c.attrs.insert("code_bits".into(), BoundAttr::U32(0));
        c.attrs.insert("codes_lo".into(), BoundAttr::U32(0));
        c.attrs.insert("codes_hi".into(), BoundAttr::U32(0));
        eval_and_verify(specs, &dev, "gather.embed", &c, true);

        let mut c = CallSnapshot {
            symbol: "gather.ngram_ids".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut c, "ids", Dtype::I32, 16, 1);
        set_slot(&mut c, "state", Dtype::I32, 4, 2);
        set_slot(&mut c, "ngram_ids", Dtype::I32, 16, 8);
        c.attrs.insert("chunked".into(), BoundAttr::Bool(false));
        c.attrs.insert("lanes".into(), BoundAttr::U32(0));
        c.attrs.insert("ngram".into(), BoundAttr::U32(3));
        c.attrs.insert("heads".into(), BoundAttr::U32(8));
        c.attrs.insert("heads_per_ngram".into(), BoundAttr::U32(4));
        c.attrs.insert("eos".into(), BoundAttr::U32(0));
        c.attrs.insert("atoms".into(), BoundAttr::U32(1));
        c.attrs.insert("write_state".into(), BoundAttr::Bool(true));
        eval_and_verify(specs, &dev, "gather.ngram_ids", &c, true);

        // conv.upsample
        let mut c = CallSnapshot {
            symbol: "conv.upsample".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut c, "x", Dtype::Bf16, 16, 64);
        set_slot(&mut c, "y", Dtype::Bf16, 16, 64);
        set_slot(&mut c, "grid", Dtype::I32, 2, 4);
        set_slot(&mut c, "y_grid", Dtype::I32, 2, 4);
        c.attrs.insert("ft".into(), BoundAttr::U32(1));
        c.attrs.insert("fh".into(), BoundAttr::U32(2));
        c.attrs.insert("fw".into(), BoundAttr::U32(2));
        c.attrs.insert("keep_first".into(), BoundAttr::Bool(false));
        eval_and_verify(specs, &dev, "conv.upsample", &c, true);

        // conv.pixel_shuffle / unpatchify
        for sym in ["conv.pixel_shuffle", "conv.unpatchify"] {
            let mut c = CallSnapshot {
                symbol: sym.into(),
                bucket_rows: 16,
                ..Default::default()
            };
            set_slot(&mut c, "x", Dtype::Bf16, 16, 128);
            set_slot(&mut c, "y", Dtype::Bf16, 16, 16);
            set_slot(&mut c, "grid", Dtype::I32, 2, 4);
            set_slot(&mut c, "y_grid", Dtype::I32, 2, 4);
            c.attrs.insert("r1".into(), BoundAttr::U32(2));
            c.attrs.insert("r2".into(), BoundAttr::U32(2));
            c.attrs.insert("r3".into(), BoundAttr::U32(2));
            c.attrs.insert("trim_t".into(), BoundAttr::U32(0));
            eval_and_verify(specs, &dev, sym, &c, true);
        }

        // conv.pixel_unshuffle / patchify
        for sym in ["conv.pixel_unshuffle", "conv.patchify"] {
            let mut c = CallSnapshot {
                symbol: sym.into(),
                bucket_rows: 16,
                ..Default::default()
            };
            set_slot(&mut c, "x", Dtype::Bf16, 16, 16);
            set_slot(&mut c, "y", Dtype::Bf16, 16, 128);
            set_slot(&mut c, "grid", Dtype::I32, 2, 4);
            set_slot(&mut c, "y_grid", Dtype::I32, 2, 4);
            c.attrs.insert("r1".into(), BoundAttr::U32(2));
            c.attrs.insert("r2".into(), BoundAttr::U32(2));
            c.attrs.insert("r3".into(), BoundAttr::U32(2));
            eval_and_verify(specs, &dev, sym, &c, true);
        }

        // conv.avg_down
        let mut c = CallSnapshot {
            symbol: "conv.avg_down".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut c, "x", Dtype::Bf16, 16, 32);
        set_slot(&mut c, "y", Dtype::Bf16, 16, 64);
        set_slot(&mut c, "grid", Dtype::I32, 2, 4);
        set_slot(&mut c, "y_grid", Dtype::I32, 2, 4);
        c.attrs.insert("r1".into(), BoundAttr::U32(2));
        c.attrs.insert("r2".into(), BoundAttr::U32(2));
        c.attrs.insert("r3".into(), BoundAttr::U32(2));
        c.attrs.insert("group".into(), BoundAttr::U32(4));
        eval_and_verify(specs, &dev, "conv.avg_down", &c, true);

        // conv.cache_store
        let mut c = CallSnapshot {
            symbol: "conv.cache_store".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut c, "x", Dtype::Bf16, 16, 128);
        set_slot(&mut c, "cache_in", Dtype::Bf16, 16, 128);
        set_slot(&mut c, "cache", Dtype::Bf16, 16, 128);
        set_slot(&mut c, "grid", Dtype::I32, 2, 4);
        set_slot(&mut c, "x_out", Dtype::Bf16, 16, 128);
        c.attrs.insert("frames".into(), BoundAttr::U32(2));
        c.attrs.insert("atoms".into(), BoundAttr::U32(4));
        c.attrs.insert("row_elems".into(), BoundAttr::U32(512));
        c.attrs.insert("clip_lanes_lo".into(), BoundAttr::U32(0));
        c.attrs.insert("clip_lanes_hi".into(), BoundAttr::U32(0));
        c.attrs.insert("lane_base".into(), BoundAttr::U32(0));
        eval_and_verify(specs, &dev, "conv.cache_store", &c, true);

        // conv.conv3d
        let mut c = CallSnapshot {
            symbol: "conv.conv3d".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut c, "x", Dtype::Bf16, 16, 16);
        set_slot(&mut c, "y", Dtype::Bf16, 16, 32);
        set_slot(&mut c, "w", Dtype::Bf16, 32, 16);
        set_slot(&mut c, "bias", Dtype::F32, 1, 32);
        set_slot(&mut c, "grid", Dtype::I32, 2, 4);
        set_slot(&mut c, "y_grid", Dtype::I32, 2, 4);
        c.attrs.insert("kt".into(), BoundAttr::U32(1));
        c.attrs.insert("kh".into(), BoundAttr::U32(1));
        c.attrs.insert("kw".into(), BoundAttr::U32(1));
        c.attrs.insert("st".into(), BoundAttr::U32(1));
        c.attrs.insert("sh".into(), BoundAttr::U32(1));
        c.attrs.insert("sw".into(), BoundAttr::U32(1));
        c.attrs.insert("pt".into(), BoundAttr::U32(0));
        c.attrs.insert("ph".into(), BoundAttr::U32(0));
        c.attrs.insert("pw".into(), BoundAttr::U32(0));
        c.attrs.insert("causal".into(), BoundAttr::Bool(false));
        c.attrs.insert("replicate".into(), BoundAttr::Bool(false));
        c.attrs.insert("dt".into(), BoundAttr::U32(1));
        c.attrs.insert("dh".into(), BoundAttr::U32(1));
        c.attrs.insert("dw".into(), BoundAttr::U32(1));
        c.attrs.insert("depthwise".into(), BoundAttr::Bool(false));
        c.attrs.insert("aligned16".into(), BoundAttr::Bool(true));
        eval_and_verify(specs, &dev, "conv.conv3d", &c, true);

        // conv.grid & conv.cells
        let mut c = CallSnapshot {
            symbol: "conv.grid".into(),
            bucket_rows: 2,
            ..Default::default()
        };
        set_slot(&mut c, "grid", Dtype::I32, 2, 4);
        set_slot(&mut c, "y", Dtype::I32, 2, 4);
        for (k, v) in [
            ("kind", 0u32),
            ("a0", 3),
            ("a1", 3),
            ("a2", 3),
            ("b0", 1),
            ("b1", 1),
            ("b2", 1),
            ("c0", 1),
            ("c1", 1),
            ("c2", 1),
            ("d0", 1),
            ("d1", 1),
            ("d2", 1),
            ("flag", 0),
        ] {
            c.attrs.insert(k.into(), BoundAttr::U32(v));
        }
        eval_and_verify(specs, &dev, "conv.grid", &c, true);

        let mut c = CallSnapshot {
            symbol: "conv.cells".into(),
            bucket_rows: 2,
            ..Default::default()
        };
        set_slot(&mut c, "tgrid", Dtype::I32, 2, 4);
        set_slot(&mut c, "positions", Dtype::I32, 16, 1);
        set_slot(&mut c, "y", Dtype::F32, 16, 6);
        c.attrs.insert("axis".into(), BoundAttr::U32(0));
        eval_and_verify(specs, &dev, "conv.cells", &c, true);
    }

    #[test]
    fn rocm_linear_ssm_and_attn_primitives_resolve_and_configure() {
        let specs = poem_compiler::kernels::builtin_specs("rocm");
        let dev = mi300x();

        // linear.matmul: dense BF16, F32Out, LmHead (BlasGemm) + F32 (lane_gemm)
        for (act_dt, w_dt, y_dt, logits, expect_blas) in [
            (Dtype::Bf16, Dtype::Bf16, Dtype::Bf16, false, true),
            (Dtype::Bf16, Dtype::Bf16, Dtype::F32, false, true),
            (Dtype::Bf16, Dtype::Bf16, Dtype::Bf16, true, true),
            (Dtype::F32, Dtype::F32, Dtype::F32, false, false),
        ] {
            let mut c = CallSnapshot {
                symbol: "linear.matmul".into(),
                bucket_rows: 16,
                ..Default::default()
            };
            set_slot(&mut c, "act", act_dt, 16, 256);
            set_slot(&mut c, "w", w_dt, 128, 256);
            set_slot(&mut c, "y", y_dt, 16, 128);
            c.attrs.insert("logits".into(), BoundAttr::Bool(logits));
            let plan = eval_and_verify(specs, &dev, "linear.matmul", &c, true);
            assert_eq!(
                matches!(plan.passes[0], PassOp::BlasGemm(_)),
                expect_blas,
                "linear.matmul ({act_dt:?}, {w_dt:?} -> {y_dt:?}, logits={logits}) pass kind mismatch"
            );
        }

        // linear.rel_bias
        let mut c = CallSnapshot {
            symbol: "linear.rel_bias".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut c, "x", Dtype::Bf16, 16, 8 * 32);
        set_slot(&mut c, "w", Dtype::Bf16, 32, 64);
        set_slot(&mut c, "y", Dtype::F32, 16, 8 * 64);
        c.attrs.insert("heads".into(), BoundAttr::U32(8));
        c.attrs.insert("d_rel".into(), BoundAttr::U32(32));
        c.attrs.insert("extent".into(), BoundAttr::U32(64));
        eval_and_verify(specs, &dev, "linear.rel_bias", &c, true);

        // linear.group_routes
        let mut c = CallSnapshot {
            symbol: "linear.group_routes".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut c, "routes", Dtype::I32, 16, 4);
        c.attrs.insert("groups".into(), BoundAttr::U32(4));
        eval_and_verify(specs, &dev, "linear.group_routes", &c, true);

        // linear.moe_route
        let mut c = CallSnapshot {
            symbol: "linear.moe_route".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut c, "logits", Dtype::Bf16, 16, 64);
        set_slot(&mut c, "routes", Dtype::I32, 16, 4);
        set_slot(&mut c, "weights", Dtype::F32, 16, 4);
        c.attrs
            .insert("score_kind".into(), BoundAttr::Str("softmax".into()));
        c.attrs.insert("experts".into(), BoundAttr::U32(64));
        c.attrs.insert("top_k".into(), BoundAttr::U32(4));
        eval_and_verify(specs, &dev, "linear.moe_route", &c, true);

        // linear.moe_combine (weighted_sum & sum_add)
        for sum_add in [false, true] {
            let mut c = CallSnapshot {
                symbol: "linear.weighted_sum".into(),
                bucket_rows: 16,
                ..Default::default()
            };
            set_slot(&mut c, "routed", Dtype::Bf16, 64, 256);
            if sum_add {
                set_slot(&mut c, "shared", Dtype::Bf16, 16, 256);
            } else {
                set_slot(&mut c, "weights", Dtype::F32, 16, 4);
            }
            set_slot(&mut c, "y", Dtype::Bf16, 16, 256);
            c.attrs.insert("aligned16".into(), BoundAttr::Bool(true));
            eval_and_verify(specs, &dev, "linear.weighted_sum", &c, true);
        }

        // ssm.dyn_conv
        let mut c = CallSnapshot {
            symbol: "ssm.dyn_conv".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut c, "x", Dtype::Bf16, 16, 64);
        set_slot(&mut c, "coeff", Dtype::Bf16, 16, 64);
        set_slot(&mut c, "base", Dtype::Bf16, 8, 64);
        set_slot(&mut c, "y", Dtype::Bf16, 16, 64);
        c.attrs.insert("side".into(), BoundAttr::U32(0));
        c.attrs.insert("taps".into(), BoundAttr::U32(4));
        c.attrs.insert("group".into(), BoundAttr::U32(8));
        c.attrs.insert("lanes".into(), BoundAttr::U32(2));
        eval_and_verify(specs, &dev, "ssm.dyn_conv", &c, true);

        // ssm.causal_conv1d (decode + chunked)
        for chunked in [false, true] {
            let mut c = CallSnapshot {
                symbol: "ssm.causal_conv1d".into(),
                bucket_rows: 16,
                ..Default::default()
            };
            set_slot(&mut c, "x", Dtype::Bf16, 16, 128);
            set_slot(&mut c, "weight", Dtype::Bf16, 128, 4);
            set_slot(&mut c, "bias", Dtype::Bf16, 1, 128);
            set_slot(&mut c, "state", Dtype::Bf16, 16, 512);
            set_slot(&mut c, "y", Dtype::Bf16, 16, 128);
            c.attrs.insert("conv_width".into(), BoundAttr::U32(4));
            c.attrs.insert("dilation".into(), BoundAttr::U32(1));
            c.attrs.insert("residual".into(), BoundAttr::Bool(false));
            c.attrs.insert("chunked".into(), BoundAttr::Bool(chunked));
            c.attrs
                .insert("lanes".into(), BoundAttr::U32(if chunked { 2 } else { 0 }));
            c.attrs.insert("atoms".into(), BoundAttr::U32(128));
            c.attrs.insert("write_state".into(), BoundAttr::Bool(true));
            c.attrs.insert("vec8_ok".into(), BoundAttr::Bool(true));
            eval_and_verify(specs, &dev, "ssm.causal_conv1d", &c, true);
        }

        // ssm.gated_delta (decode + chunked)
        for chunked in [false, true] {
            let mut c = CallSnapshot {
                symbol: "ssm.gated_delta".into(),
                bucket_rows: 16,
                ..Default::default()
            };
            set_slot(&mut c, "qkv", Dtype::Bf16, 16, 512);
            set_slot(&mut c, "gates", Dtype::F32, 16, 4);
            set_slot(&mut c, "state", Dtype::Bf16, 16, 128);
            set_slot(&mut c, "y", Dtype::F32, 16, 256);
            c.attrs.insert("k_heads".into(), BoundAttr::U32(1));
            c.attrs.insert("v_heads".into(), BoundAttr::U32(2));
            c.attrs.insert("k_dim".into(), BoundAttr::U32(128));
            c.attrs.insert("v_dim".into(), BoundAttr::U32(128));
            c.attrs.insert("q_scale".into(), BoundAttr::F32(0.08838835));
            c.attrs.insert("chunked".into(), BoundAttr::Bool(chunked));
            c.attrs
                .insert("lanes".into(), BoundAttr::U32(if chunked { 2 } else { 0 }));
            c.attrs.insert("write_state".into(), BoundAttr::Bool(true));
            c.attrs.insert("fused_decay".into(), BoundAttr::Bool(false));
            c.attrs.insert("fused_ok".into(), BoundAttr::Bool(true));
            c.attrs.insert("fla_aligned".into(), BoundAttr::Bool(true));
            eval_and_verify(specs, &dev, "ssm.gated_delta", &c, !chunked);
        }

        // ssm.kda (decode + chunked)
        for chunked in [false, true] {
            let mut c = CallSnapshot {
                symbol: "ssm.kda".into(),
                bucket_rows: 16,
                ..Default::default()
            };
            set_slot(&mut c, "mixed", Dtype::Bf16, 16, 768);
            set_slot(&mut c, "f", Dtype::Bf16, 16, 256);
            set_slot(&mut c, "b", Dtype::Bf16, 16, 2);
            set_slot(&mut c, "dt_bias", Dtype::F32, 1, 256);
            set_slot(&mut c, "a_log", Dtype::F32, 1, 2);
            set_slot(&mut c, "state", Dtype::F32, 16, 128);
            set_slot(&mut c, "y", Dtype::F32, 16, 256);
            c.attrs.insert("heads".into(), BoundAttr::U32(2));
            c.attrs.insert("head_dim".into(), BoundAttr::U32(128));
            c.attrs.insert("norm_eps".into(), BoundAttr::F32(1e-5));
            c.attrs.insert("gate_floor".into(), BoundAttr::F32(0.0));
            c.attrs.insert("chunked".into(), BoundAttr::Bool(chunked));
            c.attrs
                .insert("lanes".into(), BoundAttr::U32(if chunked { 2 } else { 0 }));
            c.attrs.insert("write_state".into(), BoundAttr::Bool(true));
            eval_and_verify(specs, &dev, "ssm.kda", &c, !chunked);
        }

        // ssm.mamba2 (decode + chunked)
        for chunked in [false, true] {
            let mut c = CallSnapshot {
                symbol: "ssm.mamba2".into(),
                bucket_rows: 16,
                ..Default::default()
            };
            set_slot(&mut c, "xbc", Dtype::Bf16, 16, 512);
            set_slot(&mut c, "dt", Dtype::Bf16, 16, 4);
            set_slot(&mut c, "z", Dtype::Bf16, 16, 256);
            set_slot(&mut c, "a_log", Dtype::F32, 1, 4);
            set_slot(&mut c, "dt_bias", Dtype::F32, 1, 4);
            set_slot(&mut c, "d", Dtype::F32, 1, 4);
            set_slot(&mut c, "norm", Dtype::Bf16, 1, 256);
            set_slot(&mut c, "state", Dtype::F32, 16, 128);
            set_slot(&mut c, "y", Dtype::Bf16, 16, 256);
            c.attrs.insert("heads".into(), BoundAttr::U32(4));
            c.attrs.insert("groups".into(), BoundAttr::U32(1));
            c.attrs.insert("state_dim".into(), BoundAttr::U32(128));
            c.attrs.insert("eps".into(), BoundAttr::F32(1e-5));
            c.attrs.insert("chunked".into(), BoundAttr::Bool(chunked));
            c.attrs
                .insert("lanes".into(), BoundAttr::U32(if chunked { 2 } else { 0 }));
            c.attrs.insert("write_state".into(), BoundAttr::Bool(true));
            eval_and_verify(specs, &dev, "ssm.mamba2", &c, true);
        }

        // attn.kv_append
        let mut c = CallSnapshot {
            symbol: "attn.kv_append".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut c, "k", Dtype::Bf16, 16, 1024);
        set_slot(&mut c, "v", Dtype::Bf16, 16, 1024);
        set_slot(&mut c, "write_page", Dtype::U32, 16, 1);
        set_slot(&mut c, "write_offset", Dtype::U32, 16, 1);
        c.attrs.insert("k_rows".into(), BoundAttr::U32(16));
        c.attrs.insert("num_requests".into(), BoundAttr::U32(2));
        c.attrs.insert("kv_bf16".into(), BoundAttr::Bool(true));
        c.attrs.insert("kv_fp8".into(), BoundAttr::Bool(false));
        c.attrs
            .insert("kv_layout_hnd".into(), BoundAttr::Bool(false));
        c.attrs
            .insert("kv_has_envelopes".into(), BoundAttr::Bool(false));
        c.attrs.insert("kv_page_size".into(), BoundAttr::U32(16));
        c.attrs.insert("kv_head_stride".into(), BoundAttr::U32(128));
        c.attrs.insert("kv_seq_stride".into(), BoundAttr::U32(1024));
        c.attrs
            .insert("kv_page_stride_k_elems".into(), BoundAttr::U32(16 * 1024));
        c.attrs
            .insert("kv_page_stride_v_elems".into(), BoundAttr::U32(16 * 1024));
        eval_and_verify(specs, &dev, "attn.kv_append", &c, true);

        // attn.dense
        let mut c = CallSnapshot {
            symbol: "attn.dense".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut c, "q", Dtype::Bf16, 16, 1024);
        set_slot(&mut c, "k", Dtype::Bf16, 16, 512);
        set_slot(&mut c, "v", Dtype::Bf16, 16, 512);
        set_slot(&mut c, "segments", Dtype::I32, 3, 1);
        set_slot(&mut c, "o", Dtype::Bf16, 16, 1024);
        c.attrs.insert("head_dim".into(), BoundAttr::U32(128));
        c.attrs
            .insert("sm_scale".into(), BoundAttr::F32(0.08838835));
        c.attrs.insert("q_rows".into(), BoundAttr::U32(16));
        c.attrs.insert("num_segments".into(), BoundAttr::U32(2));
        eval_and_verify(specs, &dev, "attn.dense", &c, true);

        // attn.voxel
        let mut c = CallSnapshot {
            symbol: "attn.voxel".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut c, "q", Dtype::Bf16, 16, 256);
        set_slot(&mut c, "k", Dtype::Bf16, 16, 256);
        set_slot(&mut c, "v", Dtype::Bf16, 16, 256);
        set_slot(&mut c, "grid", Dtype::I32, 2, 4);
        set_slot(&mut c, "o", Dtype::Bf16, 16, 256);
        c.attrs.insert("seg_frames".into(), BoundAttr::I32(0));
        c.attrs.insert("sm_scale".into(), BoundAttr::F32(0.0625));
        c.attrs.insert("q_rows".into(), BoundAttr::U32(16));
        c.attrs.insert("lanes".into(), BoundAttr::U32(2));
        c.attrs.insert("aligned16".into(), BoundAttr::Bool(true));
        eval_and_verify(specs, &dev, "attn.voxel", &c, true);

        // attn.replay_floor & attn.kv_ends
        let mut c = CallSnapshot {
            symbol: "attn.replay_floor".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut c, "positions", Dtype::I32, 16, 1);
        set_slot(&mut c, "floor", Dtype::I32, 16, 1);
        c.attrs.insert("mark".into(), BoundAttr::Bool(true));
        c.attrs.insert("lanes".into(), BoundAttr::U32(4));
        c.attrs.insert("atoms".into(), BoundAttr::U32(1));
        c.attrs.insert("write_state".into(), BoundAttr::Bool(true));
        eval_and_verify(specs, &dev, "attn.replay_floor", &c, true);

        let mut c = CallSnapshot {
            symbol: "attn.kv_ends".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut c, "request_of_token", Dtype::I32, 16, 1);
        set_slot(&mut c, "ends", Dtype::I32, 16, 1);
        c.attrs.insert("rows".into(), BoundAttr::U32(16));
        c.attrs.insert("kv_page_size".into(), BoundAttr::U32(16));
        eval_and_verify(specs, &dev, "attn.kv_ends", &c, true);

        // attn.mla_kv_append (with and without k_pe) & attn.index_block_mean
        let mut c = CallSnapshot {
            symbol: "attn.mla_kv_append".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut c, "kv_c", Dtype::Bf16, 16, 512);
        set_slot(&mut c, "k_pe", Dtype::Bf16, 16, 64);
        c.attrs.insert("ckv_rows".into(), BoundAttr::U32(16));
        c.attrs.insert("num_requests".into(), BoundAttr::U32(2));
        c.attrs.insert("kv_page_size".into(), BoundAttr::U32(16));
        c.attrs
            .insert("kv_keys_dtype".into(), BoundAttr::Str("bf16".into()));
        c.attrs
            .insert("kv_values_dtype".into(), BoundAttr::Str("bf16".into()));
        c.attrs.insert("kv_keys_width".into(), BoundAttr::U32(512));
        c.attrs
            .insert("kv_page_stride_k_elems".into(), BoundAttr::U32(16 * 512));
        c.attrs
            .insert("kv_page_stride_v_elems".into(), BoundAttr::U32(16 * 64));
        eval_and_verify(specs, &dev, "attn.mla_kv_append", &c, true);

        let mut c = CallSnapshot {
            symbol: "attn.mla_kv_append".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut c, "kv_c", Dtype::Bf16, 16, 128);
        c.attrs.insert("ckv_rows".into(), BoundAttr::U32(16));
        c.attrs.insert("num_requests".into(), BoundAttr::U32(2));
        c.attrs.insert("kv_bf16".into(), BoundAttr::Bool(true));
        c.attrs
            .insert("kv_layout_hnd".into(), BoundAttr::Bool(false));
        c.attrs.insert("kv_seq_stride".into(), BoundAttr::U32(128));
        c.attrs.insert("kv_page_size".into(), BoundAttr::U32(16));
        c.attrs
            .insert("kv_page_stride_k_elems".into(), BoundAttr::U32(16 * 128));
        c.attrs
            .insert("kv_page_stride_v_elems".into(), BoundAttr::U32(16 * 128));
        eval_and_verify(specs, &dev, "attn.mla_kv_append", &c, true);

        let mut c = CallSnapshot {
            symbol: "attn.index_block_mean".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut c, "boundary_pos", Dtype::I32, 16, 1);
        set_slot(&mut c, "boundary_req", Dtype::I32, 16, 1);
        set_slot(&mut c, "entries", Dtype::Bf16, 16, 128);
        c.attrs.insert("head_dim".into(), BoundAttr::U32(128));
        c.attrs.insert("ratio".into(), BoundAttr::U32(4));
        c.attrs.insert("rows".into(), BoundAttr::U32(16));
        c.attrs.insert("kv_bf16".into(), BoundAttr::Bool(true));
        c.attrs
            .insert("kv_layout_hnd".into(), BoundAttr::Bool(false));
        c.attrs.insert("kv_seq_stride".into(), BoundAttr::U32(128));
        c.attrs.insert("kv_page_size".into(), BoundAttr::U32(16));
        c.attrs
            .insert("kv_page_stride_k_elems".into(), BoundAttr::U32(16 * 128));
        eval_and_verify(specs, &dev, "attn.index_block_mean", &c, true);

        // attn.pool_boundary & attn.pool_kv_append & attn.pool_lse & attn.selected
        let mut c = CallSnapshot {
            symbol: "attn.pool_boundary".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut c, "positions", Dtype::I32, 16, 1);
        set_slot(&mut c, "row_valid", Dtype::U8, 16, 1);
        set_slot(&mut c, "boundary_pos", Dtype::I32, 16, 1);
        set_slot(&mut c, "boundary_req", Dtype::I32, 16, 1);
        set_slot(&mut c, "boundary_rope", Dtype::I32, 16, 1);
        c.attrs.insert("ratio".into(), BoundAttr::U32(4));
        c.attrs.insert("rows".into(), BoundAttr::U32(16));
        c.attrs.insert("is_step".into(), BoundAttr::Bool(true));
        c.attrs.insert("num_requests".into(), BoundAttr::U32(2));
        eval_and_verify(specs, &dev, "attn.pool_boundary", &c, true);

        let mut c = CallSnapshot {
            symbol: "attn.pool_kv_append".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut c, "entries", Dtype::Bf16, 16, 512);
        set_slot(&mut c, "boundary_pos", Dtype::I32, 16, 1);
        set_slot(&mut c, "boundary_req", Dtype::I32, 16, 1);
        c.attrs.insert("rows".into(), BoundAttr::U32(16));
        c.attrs.insert("kv_bf16".into(), BoundAttr::Bool(true));
        c.attrs.insert("kv_seq_stride".into(), BoundAttr::U32(128));
        c.attrs.insert("kv_page_size".into(), BoundAttr::U32(16));
        c.attrs
            .insert("kv_page_stride_k_elems".into(), BoundAttr::U32(16 * 128));
        eval_and_verify(specs, &dev, "attn.pool_kv_append", &c, true);

        let mut c = CallSnapshot {
            symbol: "attn.pool_lse".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut c, "q", Dtype::Bf16, 16, 16 * 128);
        set_slot(&mut c, "positions", Dtype::I32, 16, 1);
        set_slot(&mut c, "request_of_token", Dtype::I32, 16, 1);
        set_slot(&mut c, "o", Dtype::Bf16, 16, 16 * 128);
        set_slot(&mut c, "lse", Dtype::F32, 16, 16);
        c.attrs.insert("ratio".into(), BoundAttr::U32(4));
        c.attrs.insert("top_k".into(), BoundAttr::U32(0));
        c.attrs.insert("heads".into(), BoundAttr::U32(16));
        c.attrs.insert("head_dim".into(), BoundAttr::U32(128));
        c.attrs
            .insert("sm_scale".into(), BoundAttr::F32(0.08838835));
        c.attrs.insert("o_rows".into(), BoundAttr::U32(16));
        c.attrs
            .insert("kv_layout_hnd".into(), BoundAttr::Bool(false));
        c.attrs.insert("kv_seq_stride".into(), BoundAttr::U32(32));
        c.attrs.insert("kv_page_size".into(), BoundAttr::U32(16));
        c.attrs
            .insert("kv_page_stride_k_elems".into(), BoundAttr::U32(16 * 32));
        eval_and_verify(specs, &dev, "attn.pool_lse", &c, true);

        let mut c = CallSnapshot {
            symbol: "attn.selected".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut c, "q", Dtype::Bf16, 16, 32 * 128);
        set_slot(&mut c, "selection", Dtype::I32, 16, 64);
        set_slot(&mut c, "o", Dtype::Bf16, 16, 32 * 128);
        c.attrs.insert("head_dim".into(), BoundAttr::U32(128));
        c.attrs.insert("kv_heads".into(), BoundAttr::U32(4));
        c.attrs
            .insert("sm_scale".into(), BoundAttr::F32(0.08838835));
        c.attrs.insert("ratio".into(), BoundAttr::U32(16));
        c.attrs.insert("per_head".into(), BoundAttr::Bool(false));
        c.attrs.insert("o_rows".into(), BoundAttr::U32(16));
        c.attrs.insert("num_requests".into(), BoundAttr::U32(2));
        c.attrs.insert("kv_page_size".into(), BoundAttr::U32(16));
        c.attrs
            .insert("kv_max_pages_per_request".into(), BoundAttr::U32(128));
        c.attrs.insert(
            "kv_page_stride_k_elems".into(),
            BoundAttr::U32(16 * 4 * 128),
        );
        c.attrs.insert(
            "kv_page_stride_v_elems".into(),
            BoundAttr::U32(16 * 4 * 128),
        );
        eval_and_verify(specs, &dev, "attn.selected", &c, false);
    }
}

#[cfg(all(test, feature = "cuda", not(feature = "rocm")))]
mod sm_tma_safeguards {
    use super::*;
    use poem::star::pattern::{CallSnapshot, DevSnapshot, eval_configure_variants};
    use poem_ir::{
        BoundAttr, ConcreteLaunchPlan, Dtype, KernelImpl, LaunchArg, LaunchPass, PassOp,
    };
    use std::collections::BTreeMap;

    fn dev_for(sm_major: u32, sm_minor: u32) -> DevSnapshot {
        let arch = format!("sm_{sm_major}{sm_minor}");
        let feats = crate::kernels_cuda::jit::Features::of(
            &arch,
            crate::kernels_cuda::jit::Toolchain::new(13, 0),
        );
        let sm_count = match sm_major {
            9 => 132,
            10 => 148,
            12 => 170,
            _ => 142,
        };
        DevSnapshot {
            target: "cuda".into(),
            sm_major,
            sm_minor,
            sm_count,
            max_smem: if sm_major >= 9 { 232_448 } else { 101_376 },
            max_smem_optin: if sm_major >= 9 { 232_448 } else { 101_376 },
            max_storage_buffers: 16,
            rows_vec: true,
            tcgen05: feats.tcgen05,
            warp_block_scale: feats.warp_block_scale,
            max_cluster: cuda_max_cluster(sm_major, sm_count, feats.tcgen05),
            ..Default::default()
        }
    }

    fn set_slot(c: &mut CallSnapshot, name: &str, dt: Dtype, rows: u32, cols: u32) {
        c.dtypes.insert(name.into(), dt);
        c.rows.insert(name.into(), rows);
        c.cols.insert(name.into(), cols);
        c.strides.insert(name.into(), cols);
    }

    struct TmaCase {
        label: &'static str,
        symbol: &'static str,
        dev: DevSnapshot,
        call: CallSnapshot,
        expect_entry_substr: &'static str,
        expect_tma_maps: usize,
        expect_memset_zero: bool,
        expect_sm89_no_tma: bool,
    }

    fn build_all_tma_cases() -> Vec<TmaCase> {
        let dev90 = dev_for(9, 0);
        let dev100 = dev_for(10, 0);
        let dev120 = dev_for(12, 0);
        let mut cases = Vec::new();

        // 1. ssm.gated_delta SM100 2-TMA (BF16 & F32)
        for (tag, y_dt) in [("bf16", Dtype::Bf16), ("f32", Dtype::F32)] {
            let mut c = CallSnapshot {
                symbol: "ssm.gated_delta".into(),
                bucket_rows: 128,
                ..Default::default()
            };
            set_slot(&mut c, "qkv", Dtype::Bf16, 128, 32 * 128 * 2 + 32 * 128);
            set_slot(&mut c, "gates", Dtype::F32, 128, 64);
            set_slot(&mut c, "y", y_dt, 128, 32 * 128);
            c.attrs.insert("k_heads".into(), BoundAttr::U32(32));
            c.attrs.insert("v_heads".into(), BoundAttr::U32(32));
            c.attrs.insert("k_dim".into(), BoundAttr::U32(128));
            c.attrs.insert("v_dim".into(), BoundAttr::U32(128));
            c.attrs
                .insert("q_scale".into(), BoundAttr::F32(1.0 / 128.0_f32.sqrt()));
            c.attrs.insert("chunked".into(), BoundAttr::Bool(true));
            c.attrs.insert("write_state".into(), BoundAttr::Bool(true));
            c.attrs.insert("lanes".into(), BoundAttr::U32(4));
            c.attrs.insert("fla_aligned".into(), BoundAttr::Bool(true));
            c.tuning.insert("ssm_gdn_tc5".into(), BoundAttr::Bool(true));
            cases.push(TmaCase {
                label: if tag == "bf16" {
                    "ssm.gated_delta SM100 2-TMA bf16"
                } else {
                    "ssm.gated_delta SM100 2-TMA f32"
                },
                symbol: "ssm.gated_delta",
                dev: dev100.clone(),
                call: c,
                expect_entry_substr: "pie_gdn_chunked_tc5",
                expect_tma_maps: 2,
                expect_memset_zero: false,
                expect_sm89_no_tma: true,
            });
        }

        // 2. fused.hc_fold_pre SM100 6-TMA + ZEROED_SCRATCH + PDL (including rows=64 < box_dim=128)
        for (label, hc_rows) in [
            ("fused.hc_fold_pre SM100 6-TMA (128 rows)", 128u32),
            ("fused.hc_fold_pre SM100 6-TMA (64 rows < box 128)", 64u32),
        ] {
            let mut c = CallSnapshot {
                symbol: "fused.hc_fold_pre".into(),
                bucket_rows: hc_rows,
                ..Default::default()
            };
            set_slot(&mut c, "x", Dtype::Bf16, hc_rows, 1024);
            set_slot(&mut c, "residual", Dtype::Bf16, hc_rows, 4096);
            set_slot(&mut c, "post_in", Dtype::F32, hc_rows, 4);
            set_slot(&mut c, "comb_in", Dtype::F32, hc_rows, 16);
            set_slot(&mut c, "plane", Dtype::F32, 24, 4096);
            set_slot(&mut c, "scale", Dtype::F32, 1, 3);
            set_slot(&mut c, "base", Dtype::F32, 1, 24);
            set_slot(&mut c, "weight", Dtype::Bf16, 1, 1024);
            set_slot(&mut c, "folded", Dtype::Bf16, hc_rows, 4096);
            set_slot(&mut c, "post", Dtype::F32, hc_rows, 4);
            set_slot(&mut c, "comb", Dtype::F32, hc_rows, 16);
            set_slot(&mut c, "y", Dtype::Bf16, hc_rows, 1024);
            c.attrs.insert("mix_eps".into(), BoundAttr::F32(1e-6));
            c.attrs.insert("streams".into(), BoundAttr::U32(4));
            c.attrs.insert("gate_eps".into(), BoundAttr::F32(1e-6));
            c.attrs.insert("alpha".into(), BoundAttr::F32(2.0));
            c.attrs.insert("sinkhorn".into(), BoundAttr::U32(20));
            c.attrs.insert("norm_eps".into(), BoundAttr::F32(1e-5));
            c.tuning.insert("hc_mega_from".into(), BoundAttr::U32(43));
            c.tuning
                .insert("hc_mega_until".into(), BoundAttr::U32(1120));
            c.tuning.insert("pdl".into(), BoundAttr::Bool(true));
            cases.push(TmaCase {
                label,
                symbol: "fused.hc_fold_pre",
                dev: dev100.clone(),
                call: c,
                expect_entry_substr: "pie_hc_fold_pre_tc5",
                expect_tma_maps: 6,
                expect_memset_zero: false,
                expect_sm89_no_tma: true,
            });
        }

        // 3. attn.index_topk SM100 2-TMA BF16 + FP4 + 2-pass select
        {
            let mut c = CallSnapshot {
                symbol: "attn.index_topk".into(),
                bucket_rows: 512,
                ..Default::default()
            };
            set_slot(&mut c, "q", Dtype::Bf16, 512, 32 * 128);
            set_slot(&mut c, "weights", Dtype::Bf16, 512, 32);
            set_slot(&mut c, "positions", Dtype::I32, 512, 1);
            set_slot(&mut c, "request_of_token", Dtype::I32, 512, 1);
            set_slot(&mut c, "selection", Dtype::I32, 512, 2048);
            c.attrs
                .insert("score_kind".into(), BoundAttr::Str("pooled".into()));
            c.attrs.insert("heads".into(), BoundAttr::U32(32));
            c.attrs.insert("head_dim".into(), BoundAttr::U32(128));
            c.attrs.insert("top_k".into(), BoundAttr::U32(2048));
            c.attrs.insert("ratio".into(), BoundAttr::U32(1));
            c.attrs.insert("rows".into(), BoundAttr::U32(512));
            c.attrs.insert("num_requests".into(), BoundAttr::U32(4));
            c.attrs.insert("kv_page_size".into(), BoundAttr::U32(16));
            c.attrs
                .insert("kv_max_pages_per_request".into(), BoundAttr::U32(256));
            c.attrs
                .insert("kv_page_stride_k_elems".into(), BoundAttr::U32(16 * 128));
            c.attrs.insert("kv_packed".into(), BoundAttr::Bool(true));
            c.attrs.insert("kv_cells".into(), BoundAttr::U32(4096));
            c.attrs
                .insert("kv_keys_dtype".into(), BoundAttr::Str("bf16".into()));
            c.attrs.insert("kv_seq_stride".into(), BoundAttr::U32(128));
            c.attrs
                .insert("kv_layout_hnd".into(), BoundAttr::Bool(false));
            c.attrs.insert("aligned16".into(), BoundAttr::Bool(true));
            c.tuning.insert("index_tc5".into(), BoundAttr::Bool(true));
            cases.push(TmaCase {
                label: "attn.index_topk SM100 2-TMA BF16 + select",
                symbol: "attn.index_topk",
                dev: dev100.clone(),
                call: c.clone(),
                expect_entry_substr: "pie_index_logits_tc5",
                expect_tma_maps: 2,
                expect_memset_zero: false,
                expect_sm89_no_tma: true,
            });

            let mut c_fp4 = c;
            c_fp4
                .attrs
                .insert("kv_keys_dtype".into(), BoundAttr::Str("u8".into()));
            c_fp4
                .attrs
                .insert("kv_seq_stride".into(), BoundAttr::U32(68));
            c_fp4
                .attrs
                .insert("kv_page_stride_k_elems".into(), BoundAttr::U32(16 * 68));
            c_fp4
                .tuning
                .insert("index_fp4_tc5".into(), BoundAttr::Bool(true));
            cases.push(TmaCase {
                label: "attn.index_topk SM100 FP4 + select",
                symbol: "attn.index_topk",
                dev: dev100.clone(),
                call: c_fp4,
                expect_entry_substr: "pie_index_logits_fp4",
                expect_tma_maps: 0,
                expect_memset_zero: false,
                expect_sm89_no_tma: true,
            });
        }

        // 4. attn.mla_paged SM100 3-TMA BF16 (single-pass & split-K) + FP8 pie_mla_sparse_e4
        {
            let mut c = CallSnapshot {
                symbol: "attn.mla_paged".into(),
                bucket_rows: 16,
                ..Default::default()
            };
            set_slot(&mut c, "q", Dtype::Bf16, 16, 64 * 512);
            set_slot(&mut c, "q_pe", Dtype::Bf16, 16, 64 * 64);
            set_slot(&mut c, "selection", Dtype::I32, 16, 2048);
            set_slot(&mut c, "o", Dtype::Bf16, 16, 64 * 512);
            c.attrs.insert("heads".into(), BoundAttr::U32(64));
            c.attrs.insert("kv_lora_rank".into(), BoundAttr::U32(512));
            c.attrs
                .insert("sm_scale".into(), BoundAttr::F32(0.044_194_17));
            c.attrs.insert("causal".into(), BoundAttr::Bool(true));
            c.attrs.insert("window".into(), BoundAttr::U32(0));
            c.attrs.insert("o_rows".into(), BoundAttr::U32(16));
            c.attrs.insert("num_requests".into(), BoundAttr::U32(16));
            c.attrs.insert("kv_page_size".into(), BoundAttr::U32(16));
            c.attrs.insert("kv_packed".into(), BoundAttr::Bool(true));
            c.attrs.insert("kv_cells".into(), BoundAttr::U32(4096));
            c.attrs
                .insert("kv_keys_dtype".into(), BoundAttr::Str("bf16".into()));
            c.attrs
                .insert("kv_values_dtype".into(), BoundAttr::Str("bf16".into()));
            c.attrs.insert("kv_keys_width".into(), BoundAttr::U32(512));
            c.attrs
                .insert("kv_page_stride_k_elems".into(), BoundAttr::U32(16 * 512));
            c.attrs
                .insert("kv_page_stride_v_elems".into(), BoundAttr::U32(16 * 64));
            c.attrs.insert("aligned16".into(), BoundAttr::Bool(true));
            c.tuning.insert("mla_sparse".into(), BoundAttr::Bool(true));
            cases.push(TmaCase {
                label: "attn.mla_paged SM100 3-TMA BF16",
                symbol: "attn.mla_paged",
                dev: dev100.clone(),
                call: c.clone(),
                expect_entry_substr: "pie_mla_sparse",
                expect_tma_maps: 3,
                expect_memset_zero: false,
                expect_sm89_no_tma: true,
            });

            let mut c_fp8 = c;
            c_fp8
                .attrs
                .insert("kv_keys_dtype".into(), BoundAttr::Str("u8".into()));
            c_fp8
                .attrs
                .insert("kv_keys_width".into(), BoundAttr::U32(576));
            cases.push(TmaCase {
                label: "attn.mla_paged SM100 FP8 pie_mla_sparse_e4",
                symbol: "attn.mla_paged",
                dev: dev100.clone(),
                call: c_fp8,
                expect_entry_substr: "pie_mla_sparse",
                expect_tma_maps: 0,
                expect_memset_zero: false,
                expect_sm89_no_tma: true,
            });
        }

        // 5. attn.window_sink & fused.pool_attention SM100 5-TMA BF16
        {
            let mut c = CallSnapshot {
                symbol: "attn.window_sink".into(),
                bucket_rows: 128,
                ..Default::default()
            };
            set_slot(&mut c, "q", Dtype::Bf16, 128, 64 * 512);
            set_slot(&mut c, "positions", Dtype::I32, 128, 1);
            set_slot(&mut c, "request_of_token", Dtype::I32, 128, 1);
            set_slot(&mut c, "sink", Dtype::F32, 1, 64);
            set_slot(&mut c, "o", Dtype::Bf16, 128, 64 * 512);
            c.attrs.insert("head_dim".into(), BoundAttr::U32(512));
            c.attrs.insert("window".into(), BoundAttr::U32(128));
            c.attrs
                .insert("sm_scale".into(), BoundAttr::F32(0.044_194_17));
            c.attrs.insert("o_rows".into(), BoundAttr::U32(128));
            c.attrs.insert("kv_page_size".into(), BoundAttr::U32(16));
            c.attrs
                .insert("kv_page_stride_k_elems".into(), BoundAttr::U32(16 * 512));
            c.attrs.insert("kv_seq_stride".into(), BoundAttr::U32(512));
            c.attrs
                .insert("kv_layout_hnd".into(), BoundAttr::Bool(false));
            c.attrs
                .insert("kv_keys_dtype".into(), BoundAttr::Str("bf16".into()));
            c.attrs.insert("kv_packed".into(), BoundAttr::Bool(true));
            c.attrs.insert("kv_cells".into(), BoundAttr::U32(4096));
            cases.push(TmaCase {
                label: "attn.window_sink SM100 5-TMA BF16",
                symbol: "attn.window_sink",
                dev: dev100.clone(),
                call: c,
                expect_entry_substr: "pie_compressed_sparse",
                expect_tma_maps: 5,
                expect_memset_zero: false,
                expect_sm89_no_tma: true,
            });
        }
        {
            let mut c = CallSnapshot {
                symbol: "fused.pool_attention".into(),
                bucket_rows: 128,
                ..Default::default()
            };
            set_slot(&mut c, "q", Dtype::Bf16, 128, 64 * 512);
            set_slot(&mut c, "positions", Dtype::I32, 128, 1);
            set_slot(&mut c, "requests", Dtype::I32, 128, 1);
            set_slot(&mut c, "sink", Dtype::F32, 1, 64);
            set_slot(&mut c, "o_out", Dtype::Bf16, 128, 64 * 512);
            c.attrs.insert("d".into(), BoundAttr::U32(512));
            c.attrs.insert("heads".into(), BoundAttr::U32(64));
            c.attrs.insert("kv_heads".into(), BoundAttr::U32(1));
            c.attrs.insert("ratio".into(), BoundAttr::U32(4));
            c.attrs
                .insert("sm_scale".into(), BoundAttr::F32(0.044_194_17));
            c.attrs.insert("window".into(), BoundAttr::U32(128));
            c.attrs.insert("top_k".into(), BoundAttr::U32(0));
            c.attrs.insert("rotated".into(), BoundAttr::Bool(false));
            // Distinct `cache` and `entries` pool attributes (including compact entries).
            c.attrs
                .insert("cache_kv_page_size".into(), BoundAttr::U32(16));
            c.attrs
                .insert("cache_kv_seq_stride".into(), BoundAttr::U32(512));
            c.attrs
                .insert("cache_kv_layout_hnd".into(), BoundAttr::Bool(false));
            c.attrs
                .insert("cache_kv_packed".into(), BoundAttr::Bool(true));
            c.attrs
                .insert("cache_kv_keys_dtype".into(), BoundAttr::Str("bf16".into()));
            c.attrs
                .insert("cache_kv_cells".into(), BoundAttr::U32(8192));
            c.attrs.insert(
                "cache_kv_page_stride_k_elems".into(),
                BoundAttr::U32(16 * 512),
            );
            c.attrs
                .insert("entries_kv_page_size".into(), BoundAttr::U32(16));
            c.attrs
                .insert("entries_kv_seq_stride".into(), BoundAttr::U32(128));
            c.attrs
                .insert("entries_kv_layout_hnd".into(), BoundAttr::Bool(false));
            c.attrs
                .insert("entries_kv_packed".into(), BoundAttr::Bool(true));
            c.attrs.insert(
                "entries_kv_keys_dtype".into(),
                BoundAttr::Str("bf16".into()),
            );
            c.attrs
                .insert("entries_kv_cells".into(), BoundAttr::U32(4096));
            c.attrs.insert(
                "entries_kv_page_stride_k_elems".into(),
                BoundAttr::U32(16 * 128),
            );
            c.tuning
                .insert("compressed_decode_until".into(), BoundAttr::U32(64));
            cases.push(TmaCase {
                label: "fused.pool_attention SM100 5-TMA BF16 (compact dual-pool prefill)",
                symbol: "fused.pool_attention",
                dev: dev100.clone(),
                call: c,
                expect_entry_substr: "pie_compressed_sparse",
                expect_tma_maps: 5,
                expect_memset_zero: false,
                expect_sm89_no_tma: true,
            });
        }

        // 6. fused.matmul_moe_route SM100 2-TMA + cluster + PDL
        {
            let mut c = CallSnapshot {
                symbol: "fused.matmul_moe_route".into(),
                bucket_rows: 128,
                ..Default::default()
            };
            set_slot(&mut c, "act", Dtype::Bf16, 128, 2048);
            set_slot(&mut c, "w", Dtype::Bf16, 256, 2048);
            set_slot(&mut c, "routes", Dtype::I32, 128, 8);
            set_slot(&mut c, "weights", Dtype::F32, 128, 8);
            c.attrs.insert("experts".into(), BoundAttr::U32(256));
            c.attrs.insert("top_k".into(), BoundAttr::U32(8));
            c.attrs
                .insert("score_kind".into(), BoundAttr::Str("softmax".into()));
            c.attrs.insert("renormalize".into(), BoundAttr::Bool(true));
            c.attrs.insert("scaling".into(), BoundAttr::F32(1.0));
            c.attrs.insert("logits_bf16".into(), BoundAttr::Bool(true));
            c.tuning
                .insert("gate_tc5_until".into(), BoundAttr::U32(256));
            cases.push(TmaCase {
                label: "fused.matmul_moe_route SM100 2-TMA",
                symbol: "fused.matmul_moe_route",
                dev: dev100.clone(),
                call: c,
                expect_entry_substr: "pie_moe_gate_tc5",
                expect_tma_maps: 2,
                expect_memset_zero: false,
                expect_sm89_no_tma: true,
            });
        }

        // 7. fused.moe_mega SM100 4-TMA (BF16 & W4A8 16U4_ALIGN16B using real bound.rs `e4m3_128`)
        for (label, bank_dt, w4) in [
            ("fused.moe_mega SM100 4-TMA BF16", Dtype::Bf16, false),
            (
                "fused.moe_mega SM100 4-TMA W4A8 16U4_ALIGN16B",
                Dtype::Mxfp4,
                true,
            ),
        ] {
            let mut c = CallSnapshot {
                symbol: "fused.moe_mega".into(),
                bucket_rows: 16,
                ..Default::default()
            };
            set_slot(&mut c, "x", Dtype::Bf16, 16, 1024);
            set_slot(&mut c, "routes", Dtype::I32, 16, 4);
            set_slot(&mut c, "weights", Dtype::F32, 16, 4);
            let up_cols = if w4 { 256 * 1024 } else { 2 * 256 * 1024 };
            let down_cols = if w4 { (1024 * 256) / 2 } else { 1024 * 256 };
            set_slot(&mut c, "bank", bank_dt, 8, up_cols);
            set_slot(&mut c, "down", bank_dt, 8, down_cols);
            set_slot(&mut c, "y", Dtype::Bf16, 16, 1024);
            c.attrs.insert("0".into(), BoundAttr::Bool(w4));
            c.attrs.insert(
                "1".into(),
                if w4 {
                    BoundAttr::Str("e4m3_128".into())
                } else {
                    BoundAttr::None
                },
            );
            c.attrs.insert("2".into(), BoundAttr::Str("swiglu".into()));
            c.attrs.insert(
                "3".into(),
                if w4 {
                    BoundAttr::F32(7.0)
                } else {
                    BoundAttr::None
                },
            );
            c.attrs.insert("4".into(), BoundAttr::U32(256));
            c.attrs.insert("5".into(), BoundAttr::Bool(w4));
            c.attrs.insert("6".into(), BoundAttr::Bool(false));
            cases.push(TmaCase {
                label,
                symbol: "fused.moe_mega",
                dev: dev100.clone(),
                call: c,
                expect_entry_substr: "pie_mega_moe",
                expect_tma_maps: 4,
                expect_memset_zero: false,
                expect_sm89_no_tma: true,
            });
        }

        // 8. linear.moe_select SM90 FP8 W8A8 TMA (+ MemsetZero) & wgtma, SM120 MXFP4 W4A8 2-TMA (+ ws)
        {
            let mut c = CallSnapshot {
                symbol: "linear.indexed_matmul".into(),
                bucket_rows: 64,
                ..Default::default()
            };
            set_slot(&mut c, "x", Dtype::Bf16, 64, 2048);
            set_slot(&mut c, "bank", Dtype::Fp8b128, 32, 1024 * 2048);
            set_slot(&mut c, "routes", Dtype::I32, 64, 4);
            set_slot(&mut c, "y", Dtype::Bf16, 256, 1024);
            c.attrs
                .insert("mode".into(), BoundAttr::Str("fp8a8_tma".into()));
            c.attrs.insert("gran".into(), BoundAttr::U32(128));
            c.attrs.insert("tabled".into(), BoundAttr::Bool(false));
            c.attrs.insert("windowed".into(), BoundAttr::Bool(false));
            c.attrs.insert("ws".into(), BoundAttr::Bool(false));
            cases.push(TmaCase {
                label: "linear.moe_select SM90 FP8 W8A8 TMA + MemsetZero",
                symbol: "linear.indexed_matmul",
                dev: dev90.clone(),
                call: c.clone(),
                expect_entry_substr: "moe_select_fp8a8_tma",
                expect_tma_maps: 1,
                expect_memset_zero: true,
                expect_sm89_no_tma: true,
            });

            let mut c_wg = c;
            c_wg.attrs
                .insert("mode".into(), BoundAttr::Str("fp8a8_wgtma".into()));
            cases.push(TmaCase {
                label: "linear.moe_select SM90 FP8 W8A8 WGTMA",
                symbol: "linear.indexed_matmul",
                dev: dev90.clone(),
                call: c_wg,
                expect_entry_substr: "moe_select_fp8a8_wgtma",
                expect_tma_maps: 1,
                expect_memset_zero: false,
                expect_sm89_no_tma: true,
            });
        }
        for (label, ws, substr) in [
            (
                "linear.moe_select SM120 MXFP4 W4A8 2-TMA",
                false,
                "moe_select_mxfp4_w4a8_tma",
            ),
            (
                "linear.moe_select SM120 MXFP4 W4A8 2-TMA WS",
                true,
                "moe_select_mxfp4_w4a8_ws",
            ),
        ] {
            let mut c = CallSnapshot {
                symbol: "linear.indexed_matmul".into(),
                bucket_rows: 64,
                ..Default::default()
            };
            set_slot(&mut c, "x", Dtype::Bf16, 64, 2048);
            set_slot(&mut c, "bank", Dtype::Mxfp4, 32, 1024 * 2048);
            set_slot(&mut c, "routes", Dtype::I32, 64, 4);
            set_slot(&mut c, "y", Dtype::Bf16, 256, 1024);
            c.attrs
                .insert("mode".into(), BoundAttr::Str("mxfp4_w4a8_tma".into()));
            c.attrs.insert("gran".into(), BoundAttr::U32(32));
            c.attrs.insert("tabled".into(), BoundAttr::Bool(false));
            c.attrs.insert("windowed".into(), BoundAttr::Bool(false));
            c.attrs.insert("ws".into(), BoundAttr::Bool(ws));
            cases.push(TmaCase {
                label,
                symbol: "linear.indexed_matmul",
                dev: dev120.clone(),
                call: c,
                expect_entry_substr: substr,
                expect_tma_maps: 2,
                expect_memset_zero: false,
                expect_sm89_no_tma: true,
            });
        }

        // 9. linear.matmul SM100 tcgen05 (MXFP4 16U4_ALIGN16B, FP8)
        for (label, w_dt, qmode, act_gran, w_gran, min_tma) in [
            (
                "linear.matmul SM100 MXFP4 tc5 16U4_ALIGN16B",
                Dtype::Mxfp4,
                "mxfp4_e4m3",
                32u32,
                32u32,
                4usize,
            ),
            (
                "linear.matmul SM100 FP8 tc5",
                Dtype::Fp8b128,
                "fp8_e4m3",
                128,
                128,
                4,
            ),
        ] {
            let mut c = CallSnapshot {
                symbol: "linear.matmul".into(),
                bucket_rows: 128,
                ..Default::default()
            };
            set_slot(&mut c, "act", Dtype::Bf16, 128, 2048);
            set_slot(&mut c, "w", w_dt, 4096, 2048);
            set_slot(&mut c, "y", Dtype::Bf16, 128, 4096);
            c.attrs.insert("logits".into(), BoundAttr::Bool(false));
            c.attrs.insert("aligned16".into(), BoundAttr::Bool(true));
            c.attrs
                .insert("quant_mode".into(), BoundAttr::Str(qmode.into()));
            c.attrs.insert("act_gran".into(), BoundAttr::U32(act_gran));
            c.attrs.insert("w_gran".into(), BoundAttr::U32(w_gran));
            cases.push(TmaCase {
                label,
                symbol: "linear.matmul",
                dev: dev100.clone(),
                call: c,
                expect_entry_substr: "pie_tc5_gemm",
                expect_tma_maps: min_tma,
                expect_memset_zero: false,
                expect_sm89_no_tma: true,
            });
        }

        // 10. attn.paged SM100 tcgen05 prefill (`prefill_sm100.cu`)
        {
            let mut c = CallSnapshot {
                symbol: "attn.paged".into(),
                bucket_rows: 128,
                ..Default::default()
            };
            set_slot(&mut c, "q", Dtype::Bf16, 128, 16 * 128);
            set_slot(&mut c, "o", Dtype::Bf16, 128, 16 * 128);
            c.attrs.insert("head_dim".into(), BoundAttr::U32(128));
            c.attrs.insert("q_heads".into(), BoundAttr::U32(16));
            c.attrs.insert("kv_heads".into(), BoundAttr::U32(8));
            c.attrs
                .insert("sm_scale".into(), BoundAttr::F32(1.0 / 128.0_f32.sqrt()));
            c.attrs.insert("causal".into(), BoundAttr::Bool(true));
            c.attrs.insert("is_decode".into(), BoundAttr::Bool(false));
            c.attrs.insert("has_mask".into(), BoundAttr::Bool(false));
            c.attrs.insert("kv_bf16".into(), BoundAttr::Bool(true));
            c.attrs.insert("kv_fp8".into(), BoundAttr::Bool(false));
            c.attrs.insert("kv_packed".into(), BoundAttr::Bool(true));
            c.attrs.insert("hnd_layout".into(), BoundAttr::Bool(false));
            c.attrs.insert("kv_page_size".into(), BoundAttr::U32(16));
            c.attrs.insert("kv_head_stride".into(), BoundAttr::U32(128));
            c.attrs.insert("kv_cells".into(), BoundAttr::U32(4096));
            c.attrs
                .insert("kv_seq_stride".into(), BoundAttr::U32(8 * 128));
            c.attrs.insert("max_lanes".into(), BoundAttr::U32(128));
            c.attrs.insert("fire_lanes".into(), BoundAttr::U32(1));
            c.tuning.insert("prefill_tc5".into(), BoundAttr::Bool(true));
            cases.push(TmaCase {
                label: "attn.paged SM100 tcgen05 prefill (captured lanes:None)",
                symbol: "attn.paged",
                dev: dev100.clone(),
                call: c,
                expect_entry_substr: "pie_tc5_fmha_prefill",
                expect_tma_maps: 4,
                expect_memset_zero: false,
                expect_sm89_no_tma: true,
            });
        }

        cases
    }

    fn eval_cuda_spec<'a>(
        specs: &'a [poem_ir::KernelSpec],
        symbol: &str,
        call: &CallSnapshot,
        dev: &DevSnapshot,
    ) -> Option<(&'a poem_ir::PoemConfigureSpec, ConcreteLaunchPlan)> {
        for spec in specs.iter().filter(|s| s.symbol == symbol) {
            let KernelImpl::PoemConfigure(cfg) = &spec.impl_ else {
                continue;
            };
            if let Some(plan) = eval_configure_variants(cfg, call, dev)
                .unwrap_or_else(|e| panic!("configure `{symbol}` errored: {e}"))
            {
                return Some((cfg, plan));
            }
        }
        None
    }

    fn elem_bytes_of(dt: Dtype) -> u64 {
        match dt {
            Dtype::U8 | Dtype::I8 | Dtype::E4m3 | Dtype::E5m2 | Dtype::E8m0 | Dtype::Bool => 1,
            Dtype::Bf16 | Dtype::F16 | Dtype::I16 | Dtype::U16 => 2,
            Dtype::F32 | Dtype::I32 | Dtype::U32 => 4,
            Dtype::I64 | Dtype::U64 => 8,
            _ => 1,
        }
    }

    fn expected_param_sizes(pass: &LaunchPass) -> Vec<usize> {
        pass.args
            .iter()
            .map(|arg| match arg {
                LaunchArg::TmaMap { .. } | LaunchArg::TmaNull => 128,
                LaunchArg::StateRows { .. } => {
                    core::mem::size_of::<crate::kernels_cuda::StateRows>()
                }
                LaunchArg::ConstU32(_)
                | LaunchArg::ConstI32(_)
                | LaunchArg::ConstF32(_)
                | LaunchArg::LiveRows
                | LaunchArg::BucketRows
                | LaunchArg::GridBase { .. }
                | LaunchArg::Cols { .. }
                | LaunchArg::Stride { .. }
                | LaunchArg::Attr { .. } => 4,
                _ => 8,
            })
            .collect()
    }

    /// Parses CUDA ELF64 `.nv.info.<mangled>` `EIATTR_KPARAM_INFO` records directly
    /// from an NVRTC cubin (works for `sm_90a`/`sm_100a`/`sm_120a` cubins on any host
    /// without needing to load them onto matching hardware).
    fn elf_kparam_sizes(cubin: &[u8], mangled: &str) -> Option<Vec<(usize, usize)>> {
        if cubin.len() < 64 || &cubin[0..4] != b"\x7fELF" || cubin[4] != 2 {
            return None;
        }
        let u16_le = |at: usize| u16::from_le_bytes([cubin[at], cubin[at + 1]]);
        let u32_le = |at: usize| {
            u32::from_le_bytes([cubin[at], cubin[at + 1], cubin[at + 2], cubin[at + 3]])
        };
        let u64_le = |at: usize| {
            u64::from_le_bytes([
                cubin[at],
                cubin[at + 1],
                cubin[at + 2],
                cubin[at + 3],
                cubin[at + 4],
                cubin[at + 5],
                cubin[at + 6],
                cubin[at + 7],
            ])
        };
        let shoff = u64_le(40) as usize;
        let shentsize = u16_le(58) as usize;
        let shnum = u16_le(60) as usize;
        let shstrndx = u16_le(62) as usize;
        if shentsize < 64 || shstrndx >= shnum || shoff + shnum * shentsize > cubin.len() {
            return None;
        }
        let shstr_hdr = shoff + shstrndx * shentsize;
        let shstr_off = u64_le(shstr_hdr + 24) as usize;
        let shstr_sz = u64_le(shstr_hdr + 32) as usize;
        if shstr_off + shstr_sz > cubin.len() {
            return None;
        }
        let shstr = &cubin[shstr_off..shstr_off + shstr_sz];
        let want = format!(".nv.info.{mangled}");
        let mut info_sec: Option<&[u8]> = None;
        for i in 0..shnum {
            let hdr = shoff + i * shentsize;
            let name_off = u32_le(hdr) as usize;
            if name_off >= shstr.len() {
                continue;
            }
            let end = shstr[name_off..]
                .iter()
                .position(|&b| b == 0)
                .map_or(shstr.len(), |p| name_off + p);
            if &shstr[name_off..end] == want.as_bytes() {
                let off = u64_le(hdr + 24) as usize;
                let sz = u64_le(hdr + 32) as usize;
                if off + sz <= cubin.len() {
                    info_sec = Some(&cubin[off..off + sz]);
                    break;
                }
            }
        }
        let sec = info_sec?;
        let mut params: Vec<(usize, usize, usize)> = Vec::new();
        let mut pos = 0usize;
        while pos + 4 <= sec.len() {
            let fmt = sec[pos];
            let attr = sec[pos + 1];
            match fmt {
                0x01..=0x03 => pos += 4,
                0x04 => {
                    let len = u16::from_le_bytes([sec[pos + 2], sec[pos + 3]]) as usize;
                    if pos + 4 + len > sec.len() {
                        break;
                    }
                    let p = &sec[pos + 4..pos + 4 + len];
                    if attr == 0x17 && len >= 12 {
                        let ordinal = u16::from_le_bytes([p[4], p[5]]) as usize;
                        let offset = u16::from_le_bytes([p[6], p[7]]) as usize;
                        let word = u32::from_le_bytes([p[8], p[9], p[10], p[11]]);
                        let size_bytes = ((word >> 18) & 0x3fff) as usize;
                        params.push((ordinal, offset, size_bytes));
                    }
                    pos += 4 + len;
                }
                _ => break,
            }
        }
        if params.is_empty() {
            return None;
        }
        params.sort_by_key(|&(ord, _, _)| ord);
        Some(params.into_iter().map(|(_, off, sz)| (off, sz)).collect())
    }

    fn verify_tma_and_param_pack(
        label: &str,
        dev: &DevSnapshot,
        plan: &ConcreteLaunchPlan,
    ) -> (usize, bool) {
        let mut tma_count = 0usize;
        let mut has_memset = false;
        let driver_ready = crate::device::present()
            && crate::kernels_cuda::jit::bind_context().is_ok()
            && crate::kernels_cuda::jit::compute_capability_major().is_some_and(|m| m >= 9);
        for op in &plan.passes {
            match op {
                PassOp::MemsetZero(mz) => {
                    has_memset = true;
                    assert!(mz.bytes > 0, "[{label}] MemsetZero bytes must be > 0");
                    let cap = if mz.slot == "ZEROED_SCRATCH" {
                        plan.zeroed_bytes
                    } else if mz.slot == "SCRATCH" {
                        plan.scratch_bytes
                    } else {
                        u64::MAX
                    };
                    assert!(
                        mz.offset + mz.bytes <= cap,
                        "[{label}] MemsetZero `{}` [{}, {}) exceeds slab bytes {cap}",
                        mz.slot,
                        mz.offset,
                        mz.offset + mz.bytes
                    );
                }
                PassOp::Launch(pass) => {
                    assert!(
                        pass.grid[0] > 0 && pass.grid[1] > 0 && pass.grid[2] > 0,
                        "[{label}] invalid grid {:?} for {}",
                        pass.grid,
                        pass.entry
                    );
                    assert!(
                        pass.block[0] > 0 && pass.block[1] > 0 && pass.block[2] > 0,
                        "[{label}] invalid block {:?} for {}",
                        pass.block,
                        pass.entry
                    );
                    assert!(
                        pass.cluster <= dev.max_cluster,
                        "[{label}] pass `{}` cluster={} exceeds dev.max_cluster={}",
                        pass.entry,
                        pass.cluster,
                        dev.max_cluster
                    );
                    let mut pack_bytes = 0usize;
                    let align_up = |cur: usize, a: usize| (cur + a - 1) & !(a - 1);
                    for arg in &pass.args {
                        match arg {
                            LaunchArg::TmaMap {
                                slot,
                                dims,
                                box_dims,
                                strides,
                                dtype,
                                swizzle,
                                byte_offset,
                                tma_fmt,
                                from_expert_window,
                                ..
                            } => {
                                tma_count += 1;
                                // CUtensorMap is 128 bytes, 64-byte aligned in CUDA ABI.
                                pack_bytes = align_up(pack_bytes, 64) + 128;
                                assert!(
                                    *byte_offset % 16 == 0,
                                    "[{label}] TMA `{slot}` byte_offset {byte_offset} not 16B aligned"
                                );
                                assert!(
                                    *tma_fmt <= 1,
                                    "[{label}] TMA `{slot}` unknown tma_fmt {tma_fmt}"
                                );
                                assert!(
                                    matches!(*swizzle, 0 | 1 | 2 | 3 | 32 | 64 | 128),
                                    "[{label}] TMA `{slot}` unknown swizzle {swizzle}"
                                );
                                // Exact match with `gemm_sm100::encode`: rank 2 iff `dims[2] == 0`
                                // (unless `from_expert_window` derives `dims[2]` dynamically from `strides[1]`).
                                let rank = if dims[2] > 0 || (*from_expert_window && strides[1] > 0)
                                {
                                    3usize
                                } else {
                                    2usize
                                };
                                for (di, &d) in dims[..rank].iter().enumerate() {
                                    assert!(
                                        d > 0 || *from_expert_window,
                                        "[{label}] TMA `{slot}` dim[{di}] == 0 (rank={rank})"
                                    );
                                }
                                for (bi, &b) in box_dims[..rank].iter().enumerate() {
                                    assert!(
                                        (1..=256).contains(&b),
                                        "[{label}] TMA `{slot}` box_dim[{bi}]={b} outside 1..=256 (rank={rank})"
                                    );
                                }
                                for (si, &st) in strides[..(rank - 1)].iter().enumerate() {
                                    assert!(
                                        st > 0 && st % 16 == 0,
                                        "[{label}] TMA `{slot}` stride[{si}]={st} must be > 0 and 16B aligned"
                                    );
                                }
                                // 16U4_ALIGN16B: inner global dim & box must BOTH be multiples of
                                // 32 u4 elems (16 B), and TMA unpacks 16x4-bit -> 16 B in smem
                                // (`inner_smem_bytes == box_dims[0]`).
                                let smem_eb = if *tma_fmt == 1 {
                                    assert!(
                                        box_dims[0] % 32 == 0 && dims[0] % 32 == 0,
                                        "[{label}] TMA `{slot}` 16U4_ALIGN16B inner dim/box ({}/{}) not 16B aligned",
                                        dims[0],
                                        box_dims[0]
                                    );
                                    1usize
                                } else {
                                    elem_bytes_of(*dtype) as usize
                                };
                                if *swizzle > 0 {
                                    let inner_bytes = (box_dims[0] as usize) * smem_eb;
                                    let min_swizzle = match *swizzle {
                                        1 | 32 => 32,
                                        2 | 64 => 64,
                                        3 | 128 => 128,
                                        _ => 0,
                                    };
                                    assert!(
                                        inner_bytes >= min_swizzle && inner_bytes <= 128,
                                        "[{label}] TMA `{slot}` swizzle={swizzle} requires {min_swizzle}..=128 inner box bytes, got {inner_bytes}"
                                    );
                                }
                                if driver_ready {
                                    let mut test_dims = *dims;
                                    if *from_expert_window {
                                        if test_dims[1] == 0 {
                                            test_dims[1] = box_dims[1].max(128);
                                        }
                                        if rank == 3 && test_dims[2] == 0 {
                                            test_dims[2] = box_dims[2].max(2);
                                        }
                                    }
                                    encode_tma_map(
                                        0x1000_0000u64.wrapping_add(*byte_offset),
                                        test_dims,
                                        *box_dims,
                                        *strides,
                                        *dtype,
                                        *swizzle,
                                        *tma_fmt,
                                    )
                                    .unwrap_or_else(|e| {
                                        panic!(
                                            "[{label}] real driver encode_tma_map failed for `{slot}` (dims={test_dims:?}, box={box_dims:?}, strides={strides:?}, dt={dtype:?}, sw={swizzle}, fmt={tma_fmt}): {e}"
                                        )
                                    });
                                }
                            }
                            LaunchArg::TmaNull => {
                                pack_bytes = align_up(pack_bytes, 64) + 128;
                            }
                            LaunchArg::StateRows { .. } => {
                                pack_bytes = align_up(pack_bytes, 8)
                                    + core::mem::size_of::<crate::kernels_cuda::StateRows>();
                            }
                            LaunchArg::ConstU32(_)
                            | LaunchArg::ConstI32(_)
                            | LaunchArg::ConstF32(_)
                            | LaunchArg::LiveRows
                            | LaunchArg::BucketRows
                            | LaunchArg::GridBase { .. }
                            | LaunchArg::Cols { .. }
                            | LaunchArg::Stride { .. }
                            | LaunchArg::Attr { .. } => {
                                pack_bytes = align_up(pack_bytes, 4) + 4;
                            }
                            _ => {
                                pack_bytes = align_up(pack_bytes, 8) + 8;
                            }
                        }
                    }
                    assert!(
                        pack_bytes <= 4096,
                        "[{label}] pass `{}` ParamPack {pack_bytes} B exceeds 4096 B CUDA limit",
                        pass.entry
                    );
                }
                PassOp::BlasGemm(_) => {}
            }
        }
        (tma_count, has_memset)
    }

    fn verify_launch_has_no_tma(pass: &LaunchPass) -> bool {
        !pass.arch_accelerated
            && !pass
                .args
                .iter()
                .any(|a| matches!(a, LaunchArg::TmaMap { .. } | LaunchArg::TmaNull))
    }

    /// Safeguard (2): Host-only TMA descriptor & ParamPack ABI invariant verification
    /// for all SM90, SM100, and SM120 `.poem` variants (plus non-target SM89 regression guard
    /// and real CUDA driver `cuTensorMapEncodeTiled` validation).
    #[test]
    fn every_sm90_sm100_sm120_tma_descriptor_and_param_pack_satisfies_hardware_invariants() {
        let specs = poem_compiler::kernels::builtin_specs("cuda");
        let dev89 = dev_for(8, 9);
        let cases = build_all_tma_cases();
        assert!(cases.len() >= 16, "expected all Track A1+A2 TMA cases");

        for case in &cases {
            let Some((_, plan)) = eval_cuda_spec(specs, case.symbol, &case.call, &case.dev) else {
                panic!(
                    "[{}] `.poem` configure declined on sm_{}{}!",
                    case.label, case.dev.sm_major, case.dev.sm_minor
                );
            };
            let matched_entry = plan.passes.iter().any(|op| match op {
                PassOp::Launch(p) => p.entry.contains(case.expect_entry_substr),
                _ => false,
            });
            assert!(
                matched_entry,
                "[{}] expected pass containing `{}`, got: {:?}",
                case.label,
                case.expect_entry_substr,
                plan.passes
                    .iter()
                    .filter_map(|op| match op {
                        PassOp::Launch(p) => Some(p.entry.as_str()),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
            );
            let (tma_count, has_memset) = verify_tma_and_param_pack(case.label, &case.dev, &plan);
            assert!(
                tma_count >= case.expect_tma_maps,
                "[{}] expected >= {} TmaMap args, got {tma_count}",
                case.label,
                case.expect_tma_maps
            );
            if case.expect_memset_zero {
                assert!(has_memset, "[{}] expected PassOp::MemsetZero", case.label);
            }
            if case.expect_sm89_no_tma
                && let Some((_, p89)) = eval_cuda_spec(specs, case.symbol, &case.call, &dev89)
            {
                for op in &p89.passes {
                    if let PassOp::Launch(lp) = op {
                        assert!(
                            verify_launch_has_no_tma(lp),
                            "[{}] sm_89 must NOT emit arch_accelerated/TMA pass `{}`",
                            case.label,
                            lp.entry
                        );
                    }
                }
            }
        }
    }

    /// Safeguard (3): Verifies SM120 (`RTX 5090`, 170 SMs) never receives `tcgen05`
    /// kernels or `cluster > 8`, dense BF16 `linear.matmul` defaults to `blas_gemm`,
    /// and `fused.pool_attention` uses `decode_flat` at decode widths.
    #[test]
    fn sm120_arch_guards_and_policy_gates_hold() {
        let specs = poem_compiler::kernels::builtin_specs("cuda");
        let dev100 = dev_for(10, 0);
        let dev120 = dev_for(12, 0);
        assert!(!dev120.tcgen05 && dev120.warp_block_scale && dev120.max_cluster == 8);
        assert!(dev100.tcgen05 && !dev100.warp_block_scale && dev100.max_cluster == 16);

        // 1. SM120 must never admit `pie_tc5_fmha_prefill` even with `prefill_tc5 = true`.
        let cases = build_all_tma_cases();
        let prefill_case = cases
            .iter()
            .find(|c| c.symbol == "attn.paged")
            .expect("prefill case");
        if let Some((_, p120)) = eval_cuda_spec(specs, "attn.paged", &prefill_case.call, &dev120) {
            for op in &p120.passes {
                if let PassOp::Launch(lp) = op {
                    assert!(
                        !lp.entry.contains("pie_tc5_fmha_prefill"),
                        "SM120 must NOT admit tcgen05 prefill `{}`",
                        lp.entry
                    );
                }
            }
        }

        // 2. SM120 (170 SMs) `attn.index_topk` split-select must clamp cluster <= 8.
        let mut idx_call = cases
            .iter()
            .find(|c| c.symbol == "attn.index_topk" && c.expect_tma_maps == 2)
            .expect("index_topk case")
            .call
            .clone();
        idx_call.bucket_rows = 1;
        idx_call.attrs.insert("rows".into(), BoundAttr::U32(1));
        idx_call
            .attrs
            .insert("kv_max_pages_per_request".into(), BoundAttr::U32(4096));
        idx_call
            .tuning
            .insert("index_radix".into(), BoundAttr::Bool(true));
        idx_call
            .tuning
            .insert("index_split_until".into(), BoundAttr::U32(16));
        let (_, p_idx) = eval_cuda_spec(specs, "attn.index_topk", &idx_call, &dev120)
            .expect("index_topk configures on SM120");
        for op in &p_idx.passes {
            if let PassOp::Launch(lp) = op {
                assert!(
                    lp.cluster <= 8,
                    "SM120 `index_topk` pass `{}` cluster={} exceeds hardware limit 8",
                    lp.entry,
                    lp.cluster
                );
            }
        }

        // 3. Dense BF16 `linear.matmul` on SM100 stays on `blas_gemm`.
        let mut mm = CallSnapshot {
            symbol: "linear.matmul".into(),
            bucket_rows: 128,
            ..Default::default()
        };
        set_slot(&mut mm, "act", Dtype::Bf16, 128, 2048);
        set_slot(&mut mm, "w", Dtype::Bf16, 4096, 2048);
        set_slot(&mut mm, "y", Dtype::Bf16, 128, 4096);
        mm.attrs.insert("logits".into(), BoundAttr::Bool(false));
        let (_, p_mm) = eval_cuda_spec(specs, "linear.matmul", &mm, &dev100)
            .expect("dense BF16 matmul configures on SM100");
        assert!(
            matches!(p_mm.passes.as_slice(), [PassOp::BlasGemm(_)]),
            "dense BF16 matmul must stay on blas_gemm, got {:?}",
            p_mm.passes
        );

        // 4. `fused.pool_attention` at decode width (`rows <= compressed_decode_until`) selects `decode_flat`.
        let mut pool_dec = cases
            .iter()
            .find(|c| c.symbol == "fused.pool_attention")
            .expect("pool_attention case")
            .call
            .clone();
        pool_dec.bucket_rows = 16;
        set_slot(&mut pool_dec, "q", Dtype::Bf16, 16, 64 * 512);
        set_slot(&mut pool_dec, "positions", Dtype::I32, 16, 1);
        set_slot(&mut pool_dec, "requests", Dtype::I32, 16, 1);
        set_slot(&mut pool_dec, "o_out", Dtype::Bf16, 16, 64 * 512);
        let (_, p_dec) = eval_cuda_spec(specs, "fused.pool_attention", &pool_dec, &dev100)
            .expect("pool_attention decode configures on SM100");
        assert!(
            matches!(&p_dec.passes[0], PassOp::Launch(lp) if lp.entry.contains("decode_flat")),
            "pool_attention at rows=16 must select decode_flat, got {:?}",
            p_dec.passes
        );
    }

    /// Safeguard (4): Verifies real `poem_compiler` `bound.rs` outputs on catalog
    /// models match the pattern/kernel slot tables (`fused.moe_mega`,
    /// `fused.pool_attention`, `fused.matmul_moe_route`, `fused.hc_fold_pre`).
    #[test]
    fn fused_pattern_slots_match_bound_rs_on_catalog_models() {
        let catalog = poem_compiler::kernels::builtin_catalog("cuda");
        let slots_by_sym: HashMap<&str, SlotNames> = catalog
            .patterns
            .iter()
            .map(|p| {
                (
                    p.symbol.as_str(),
                    SlotNames {
                        ins: p.ins.clone(),
                        outs: p.outs.clone(),
                        attrs: p.attrs.clone(),
                    },
                )
            })
            .collect();
        let empty = std::collections::BTreeMap::new();
        let mut checked = HashMap::<String, usize>::new();

        for name in [
            "deepseek4(experts=16,layers=5,size=v4_flash)-bf16-kv-bf16",
            "deepseek4(experts=16,layers=5,size=v4_flash)-fp8b128a8-mxfp4a8-kv-e4m3@proj=fp8b128a8,experts=mxfp4a8",
            "deepseek4(size=v4p1_flash_mini)-bf16-mxfp4-kv-bf16@experts=mxfp4",
            "gpt_oss(experts=16,layers=5,size=20b)-bf16-mxfp4-kv-bf16@experts=mxfp4",
        ] {
            let tr = poem_compiler::testing::deployment(name).trace(poem_ir::Platform::Cuda);
            let tr =
                poem_compiler::fuse::select::annotate_specs_where(tr, &catalog, |_| true, &empty);
            for cover in &tr.covers {
                for cand in &cover.candidates {
                    let Some(call) = cand.call.as_ref() else {
                        continue;
                    };
                    if !matches!(
                        call.symbol.as_str(),
                        "fused.moe_mega"
                            | "fused.pool_attention"
                            | "fused.pool_attention_floored"
                            | "fused.matmul_moe_route"
                            | "fused.hc_fold_pre"
                    ) {
                        continue;
                    }
                    let slots = slots_by_sym
                        .get(call.symbol.as_str())
                        .unwrap_or_else(|| panic!("missing pattern slots for `{}`", call.symbol));
                    assert!(
                        slots.ins.len() >= call.ins.len(),
                        "{name}: `{}` pattern ins ({:?}) shorter than bound.rs ins ({})",
                        call.symbol,
                        slots.ins,
                        call.ins.len()
                    );
                    let snap = build_call_snapshot_from_trace(&tr, call, Some(slots), 128);
                    match call.symbol.as_str() {
                        "fused.moe_mega" => {
                            assert_eq!(snap.dtypes.get("x"), Some(&Dtype::Bf16));
                            assert_eq!(snap.dtypes.get("routes"), Some(&Dtype::I32));
                            assert_eq!(snap.dtypes.get("weights"), Some(&Dtype::F32));
                            assert_ne!(snap.dtypes.get("bank"), Some(&Dtype::I32));
                            assert_ne!(snap.dtypes.get("down"), Some(&Dtype::I32));
                        }
                        "fused.pool_attention" | "fused.pool_attention_floored" => {
                            assert_eq!(snap.dtypes.get("q"), Some(&Dtype::Bf16));
                            assert_eq!(snap.dtypes.get("positions"), Some(&Dtype::I32));
                            assert_eq!(snap.dtypes.get("requests"), Some(&Dtype::I32));
                            assert!(
                                matches!(snap.dtypes.get("sink"), Some(Dtype::F32 | Dtype::Bf16)),
                                "{name}: fused.pool_attention `sink` dtype mismatch: {:?}",
                                snap.dtypes
                            );
                            if let Some(sel_dt) = snap.dtypes.get("selection") {
                                assert_eq!(*sel_dt, Dtype::I32);
                            }
                            if let Some(fl_dt) = snap.dtypes.get("floor") {
                                assert_eq!(*fl_dt, Dtype::I32);
                            }
                        }
                        "fused.matmul_moe_route" => {
                            assert_eq!(call.attrs.len(), 6, "{name}: matmul_moe_route attrs");
                            assert_eq!(slots.attrs.len(), 6, "{name}: matmul_moe_route slot attrs");
                            assert!(snap.attrs.contains_key("logits_bf16"));
                        }
                        "fused.hc_fold_pre" => {
                            assert_eq!(snap.dtypes.get("x"), Some(&Dtype::Bf16));
                            assert_eq!(snap.dtypes.get("plane"), Some(&Dtype::F32));
                        }
                        _ => {}
                    }
                    *checked.entry(call.symbol.clone()).or_insert(0) += 1;
                }
            }
        }
        assert!(
            !checked.is_empty(),
            "expected catalog models to form at least one SM100 fused op"
        );
    }

    /// Safeguard (1): Evaluates every SM90/SM100/SM120 TMA `.poem` variant, compiles
    /// EVERY emitted `.cu` entry point via real NVRTC targeting `sm_90a`/`sm_100a`/`sm_120a`,
    /// AND verifies exact parameter count & byte-size ABI equality between `ParamPack`
    /// and the compiled ELF `.nv.info.<mangled>` `EIATTR_KPARAM_INFO` metadata.
    #[test]
    fn every_sm90_sm100_sm120_tma_poem_entry_compiles_with_nvrtc() {
        let specs = poem_compiler::kernels::builtin_specs("cuda");
        let cases = build_all_tma_cases();

        // Group unique (stripped_source_rel, target_arch) -> (entry -> expected ParamPack sizes)
        let mut by_unit: BTreeMap<(String, String), BTreeMap<String, Vec<usize>>> = BTreeMap::new();
        for case in &cases {
            let (cfg, plan) = eval_cuda_spec(specs, case.symbol, &case.call, &case.dev)
                .unwrap_or_else(|| panic!("[{}] configure returned None", case.label));
            for op in &plan.passes {
                let PassOp::Launch(pass) = op else { continue };
                let rel = join_kernel_source(&cfg.base_dir, &pass.source);
                let stripped = rel.strip_prefix("cuda/").unwrap_or(&rel).to_owned();
                let arch = format!(
                    "sm_{}{}{}",
                    case.dev.sm_major,
                    case.dev.sm_minor,
                    if pass.arch_accelerated { "a" } else { "" }
                );
                let expected = expected_param_sizes(pass);
                let map = by_unit.entry((stripped, arch)).or_default();
                if let Some(prev) = map.get(&pass.entry) {
                    assert_eq!(
                        prev, &expected,
                        "[{}] inconsistent ParamPack sizes for `{}`",
                        case.label, pass.entry
                    );
                } else {
                    map.insert(pass.entry.clone(), expected);
                }
            }
        }

        assert!(
            by_unit.len() >= 11,
            "expected >= 11 distinct (source, arch) NVRTC units, got {}",
            by_unit.len()
        );
        if !crate::kernels_cuda::jit::nvrtc::nvrtc_is_here() {
            return;
        }
        let mut abi_verified = 0usize;
        for ((stripped, arch), entries) in &by_unit {
            let src = crate::kernels_cuda::source::text_of(stripped)
                .unwrap_or_else(|| panic!("embedded CUDA kernel source missing: `{stripped}`"));
            let library = library_headers_for(src);
            let wanted: Vec<&str> = entries.keys().map(String::as_str).collect();
            let unit = crate::jit::compile_nvrtc(stripped, src, arch, &[], &library, &wanted)
                .unwrap_or_else(|e| {
                    panic!(
                        "NVRTC failed for `{stripped}` targeting `{arch}` (entries {wanted:?}):\n{e}"
                    )
                });
            assert!(
                !unit.cubin.is_empty(),
                "NVRTC produced empty cubin for `{stripped}` ({arch})"
            );
            for (entry, expected_sizes) in entries {
                let mangled = unit.lowered_names.get(entry).unwrap_or_else(|| {
                    panic!(
                        "NVRTC did not resolve lowered symbol `{entry}` in `{stripped}` ({arch})"
                    )
                });
                let kparams = elf_kparam_sizes(&unit.cubin, mangled).unwrap_or_else(|| {
                    panic!(
                        "ELF `.nv.info.{mangled}` missing EIATTR_KPARAM_INFO for `{entry}` in `{stripped}` ({arch})"
                    )
                });
                let actual_sizes: Vec<usize> = kparams.iter().map(|&(_, sz)| sz).collect();
                assert_eq!(
                    actual_sizes, *expected_sizes,
                    "CUDA ABI parameter mismatch for `{entry}` in `{stripped}` ({arch}):\n  cubin KPARAM_INFO = {kparams:?}\n  ParamPack sizes   = {expected_sizes:?}"
                );
                abi_verified += 1;
            }
        }
        assert!(
            abi_verified >= 15,
            "expected >= 15 TMA/helper entry points ABI-verified, got {abi_verified}"
        );
    }
}
