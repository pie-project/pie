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
//!   at `load()` under `cudaStreamCaptureModeGlobal`, rejecting any plugin
//!   that calls `cudaMalloc` or host-blocking ops inside `enqueue()`.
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
use poem_ir::{
    Binding, BoundAttr, BoundCall, CoverId, Dtype, ExecCapability, GenericLaunchSpec, KernelImpl,
    KernelSpec, PatternSpec, Realization, Trace,
};
#[cfg(all(feature = "cuda", not(feature = "rocm")))]
use poem_ir::{DimExpr, LaunchArg, ValueId};

/// Borrow the backend BLAS handle (`cublasHandle_t` on CUDA, `hipblasHandle_t` on ROCm).
fn blas_handle(ctx: &kernels_cuda::Ctx, op: &'static str) -> *mut c_void {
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

/// Static device metadata copied once at `load()` into [`PieBackendHandles`].
#[derive(Debug, Clone, Copy, Default)]
pub struct DeviceMeta {
    pub ordinal: i32,
    pub sm_count: u32,
    pub sm_arch: u32,
}

/// Slot name tables for one symbol pattern so Layer-1 `LaunchArg`s resolve by
/// name into positional `BoundCall` indices.
#[derive(Debug, Clone, Default)]
#[cfg_attr(not(all(feature = "cuda", not(feature = "rocm"))), allow(dead_code))]
struct SlotNames {
    ins: Vec<String>,
    outs: Vec<String>,
    attrs: Vec<String>,
}

/// Loaded CUDA driver module + resolved `CUfunction` handles for one Layer-1 binary.
#[cfg(all(feature = "cuda", not(feature = "rocm")))]
struct LoadedModule {
    module: crate::device::dr::CUmodule,
    funcs: HashMap<String, crate::device::dr::CUfunction>,
}

#[cfg(all(feature = "cuda", not(feature = "rocm")))]
impl Drop for LoadedModule {
    fn drop(&mut self) {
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

/// Runtime container of all loaded Layer-1 binaries and Layer-2 `.so`/static
/// plugins for one loaded [`crate::serve::Shell`].
pub struct LoadedPacks {
    specs: Vec<KernelSpec>,
    slots: HashMap<String, SlotNames>,
    registry: PluginRegistry,
    #[cfg(all(feature = "cuda", not(feature = "rocm")))]
    modules: HashMap<String, LoadedModule>,
    /// Persistent zeroed device slabs keyed by `spec_idx`.
    zeroed_slabs: HashMap<usize, Buffer>,
    /// Deduplicated per-step host/device plan slabs keyed by `shared_plan_key`.
    step_plans: HashMap<String, StepPlanSlab>,
    /// Per-cover plan state returned by Layer-2 `plan()`, keyed by `CoverId.0`.
    plan_states: HashMap<u32, PlanState>,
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
            slots: HashMap::new(),
            registry: PluginRegistry::new(),
            #[cfg(all(feature = "cuda", not(feature = "rocm")))]
            modules: HashMap::new(),
            zeroed_slabs: HashMap::new(),
            step_plans: HashMap::new(),
            plan_states: HashMap::new(),
            device: DeviceMeta::default(),
        }
    }
}

impl LoadedPacks {
    /// Loads every Layer-1 binary and Layer-2 `.so` plugin referenced by
    /// `trace.covers` once at `load()`, allocates all persistent `ZeroedSlab`
    /// and deduplicated `shared_plan_key` step-plan buffers, runs Phase-1
    /// `plan()` and the `cudaStreamCaptureModeGlobal` capture-policing gate!
    pub fn load(
        device: &Context,
        trace: &Trace,
        patterns: &[PatternSpec],
        specs: &[KernelSpec],
    ) -> Result<Self> {
        let (cc_major, cc_minor) = device.capability();
        let meta = DeviceMeta {
            ordinal: device.ordinal(),
            sm_count: device.device().num_sm,
            sm_arch: u32::try_from(cc_major).unwrap_or(0) * 10
                + u32::try_from(cc_minor).unwrap_or(0),
        };
        let mut packs = Self {
            specs: specs.to_vec(),
            slots: HashMap::new(),
            registry: PluginRegistry::new(),
            #[cfg(all(feature = "cuda", not(feature = "rocm")))]
            modules: HashMap::new(),
            zeroed_slabs: HashMap::new(),
            step_plans: HashMap::new(),
            plan_states: HashMap::new(),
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

        // Register consolidated static `pie-kernels-cuda` C-ABI pack entries (N6.2).
        #[cfg(not(feature = "rocm"))]
        {
            for &entry in pie_kernels_cuda::PACK_ENTRIES {
                packs.register_static(entry)?;
            }
        }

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

        // Phase-1 `plan()` + Capture-Policing Gate for every cover backed by a Layer-2 `.so` plugin.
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
            }
        }

        Ok(packs)
    }

    /// Registers a statically linked `rlib` kernel plugin (for single-binary /
    /// consolidated `pie-kernels-cuda` builds in N6.2).
    pub fn register_static(&mut self, entry: pie_kernel_abi::loader::StaticPackEntry) -> Result<()> {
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
            KernelImpl::Builtin => Ok(()),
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
                funcs.insert(pass.entry.clone(), func);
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
                // warmup probe under `cudaStreamCaptureModeGlobal` so any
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
    pub fn prepare_step(
        &self,
        live_rows: u32,
        lanes: u32,
        stream: *mut c_void,
    ) -> Result<()> {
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

    /// Returns the number of registered `PieKernelVtable` plugins (both
    /// consolidated static `pie-kernels-*` entries and dynamic `.so` drops).
    #[must_use]
    pub fn plugin_count(&self) -> usize {
        self.registry.len()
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
                // readout), return `Ok(None)` so `engine-cuda` falls back cleanly.
                if self.registry.get(call.symbol.as_str()).is_some()
                    && !call.outs.iter().flatten().any(|&v| run.lane_shaped(v))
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
            KernelImpl::CudaLaunch(g) => self
                .dispatch_cuda_launch(run, cover_id, bid.0 as usize, spec, call, g, rows)
                .map(Some),
            KernelImpl::SoPlugin { entry, scratch, .. } => self
                .dispatch_so_plugin(run, cover_id, bid.0 as usize, spec, call, entry, scratch, rows)
                .map(Some),
            _ => Ok(Some(false)),
        }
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
            let slots = self.slots.get(&call.symbol);
            let stream = run.ctx().stream();
            let capturing = crate::device::alloc::is_capturing(stream);
            let span = run.window().span();
            let offset_rows = span.row_offset;
            let live_rows = if span.rows > 0 { span.rows } else { rows };
            let bucket_rows = run.ctx().pad().bucket.max(live_rows);
            let (scratch_ptr, _scratch_bytes) = run.cover_scratch(cover_id);
            let zeroed_ptr = self.zeroed_slabs.get(&spec_idx).map_or(0, Buffer::ptr);

            for pass in &g.passes {
                let Some(&func) = loaded.funcs.get(&pass.entry) else {
                    return Err(KernelError::Backend {
                        op: "cuda_launch",
                        detail: format!(
                            "entry `{}` not found in module `{}`",
                            pass.entry, g.binary
                        ),
                    });
                };

                let grid = [
                    eval_dim(
                        &pass.grid[0],
                        live_rows,
                        bucket_rows,
                        self.device.sm_count,
                        run,
                        call,
                        slots,
                    ),
                    eval_dim(
                        &pass.grid[1],
                        live_rows,
                        bucket_rows,
                        self.device.sm_count,
                        run,
                        call,
                        slots,
                    ),
                    eval_dim(
                        &pass.grid[2],
                        live_rows,
                        bucket_rows,
                        self.device.sm_count,
                        run,
                        call,
                        slots,
                    ),
                ];
                let block = [
                    eval_dim(
                        &pass.block[0],
                        live_rows,
                        bucket_rows,
                        self.device.sm_count,
                        run,
                        call,
                        slots,
                    ),
                    eval_dim(
                        &pass.block[1],
                        live_rows,
                        bucket_rows,
                        self.device.sm_count,
                        run,
                        call,
                        slots,
                    ),
                    eval_dim(
                        &pass.block[2],
                        live_rows,
                        bucket_rows,
                        self.device.sm_count,
                        run,
                        call,
                        slots,
                    ),
                ];

                let needs_patch = capturing
                    && (pass.grid.iter().any(DimExpr::uses_live_rows)
                        || pass.args.iter().any(LaunchArg::needs_graph_patch));

                let mut arg_words: Vec<u64> = Vec::with_capacity(pass.args.len());
                let mut patch_params: Vec<PatchParam> = if needs_patch {
                    Vec::with_capacity(pass.args.len())
                } else {
                    Vec::new()
                };

                for arg in &pass.args {
                    let (word, pparam) = eval_launch_arg(
                        arg,
                        run,
                        call,
                        slots,
                        offset_rows,
                        live_rows,
                        bucket_rows,
                        scratch_ptr,
                        zeroed_ptr,
                    )?;
                    arg_words.push(word);
                    if needs_patch {
                        patch_params.push(pparam);
                    }
                }

                let mut ptrs: Vec<*mut c_void> = arg_words
                    .iter_mut()
                    .map(|w| (w as *mut u64).cast::<c_void>())
                    .collect();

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
                            let grid_live_div = [
                                live_div_of(&pass.grid[0]),
                                live_div_of(&pass.grid[1]),
                                live_div_of(&pass.grid[2]),
                            ];
                            crate::device::graph::record_patchable_kernel_node(
                                PatchableKernelNode {
                                    node: node.cast(),
                                    func: func.cast(),
                                    grid_live_div,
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
        let (device_plan_ptr, device_plan_bytes) = self.step_plans.get(plan_key).map_or((0, 0), |s| {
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
        // Borrow the live `kernels_cuda::Ctx` (carrying `tuning`, `stage`, `pad`,
        // `cublas`, and device props) for the duration of this synchronous
        // `enqueue()` call so consolidated CUDA packs honor every profile knob
        // (e.g. `elemwise.rows_vec`, `pdl`) and staged CUDA Graph window.
        handles.device_props = core::ptr::from_ref(run.ctx()).cast();
        let device_window_ptr = match run.ctx().stage() {
            kernels_cuda::ArgValue::Ptr(ptr) => ptr,
            _ => 0,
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
/// `cudaStreamCaptureModeGlobal`. If the plugin calls `cudaMalloc`,
/// `cudaStreamSynchronize`, or any capture-illegal API inside `enqueue()`,
/// CUDA aborts the capture and `load()` refuses the plugin immediately!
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
                "cudaStreamBeginCapture(GlobalCapturePolice)",
                rt::cudaStreamBeginCapture(
                    stream.cast(),
                    rt::cudaStreamCaptureMode::cudaStreamCaptureModeGlobal,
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

fn tensor_to_view(t: kernels_cuda::Tensor, mutable: bool) -> PieTensorView {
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

#[cfg(all(feature = "cuda", not(feature = "rocm")))]
fn live_div_of(expr: &DimExpr) -> u32 {
    match *expr {
        DimExpr::LiveRowsCeilDiv(d) => d.max(1),
        _ => 0,
    }
}

#[cfg(all(feature = "cuda", not(feature = "rocm")))]
fn find_in_slot(call: &BoundCall, slots: Option<&SlotNames>, name: &str) -> Option<ValueId> {
    if let Ok(idx) = name.parse::<usize>() {
        return call.opt_in(idx);
    }
    let idx = slots?.ins.iter().position(|s| s == name)?;
    call.opt_in(idx)
}

#[cfg(all(feature = "cuda", not(feature = "rocm")))]
fn find_out_slot(call: &BoundCall, slots: Option<&SlotNames>, name: &str) -> Option<ValueId> {
    if let Ok(idx) = name.parse::<usize>() {
        return call.opt_out(idx);
    }
    let idx = slots?.outs.iter().position(|s| s == name)?;
    call.opt_out(idx)
}

#[cfg(all(feature = "cuda", not(feature = "rocm")))]
fn find_any_slot(call: &BoundCall, slots: Option<&SlotNames>, name: &str) -> Option<ValueId> {
    find_in_slot(call, slots, name).or_else(|| find_out_slot(call, slots, name))
}

#[cfg(all(feature = "cuda", not(feature = "rocm")))]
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

#[cfg(all(feature = "cuda", not(feature = "rocm")))]
fn eval_dim(
    expr: &DimExpr,
    live_rows: u32,
    bucket_rows: u32,
    sm_count: u32,
    run: &Run<'_>,
    call: &BoundCall,
    slots: Option<&SlotNames>,
) -> u32 {
    match expr {
        DimExpr::Const(c) => *c,
        DimExpr::LiveRowsCeilDiv(d) => live_rows.max(1).div_ceil((*d).max(1)),
        DimExpr::BucketRowsCeilDiv(d) => bucket_rows.max(1).div_ceil((*d).max(1)),
        DimExpr::ColsCeilDiv { slot, div } => {
            let cols = find_any_slot(call, slots, slot).map_or(1, |v| run.tensor(v).width);
            cols.max(1).div_ceil((*div).max(1))
        }
        DimExpr::AttrCeilDiv { name, div } => {
            let val = match find_attr(call, slots, name) {
                Some(BoundAttr::U32(n)) => *n,
                Some(BoundAttr::I32(n)) => u32::try_from(*n).unwrap_or(1),
                _ => 1,
            };
            val.max(1).div_ceil((*div).max(1))
        }
        DimExpr::SmCountMul(m) => sm_count.max(1).saturating_mul((*m).max(1)),
    }
}

#[cfg(all(feature = "cuda", not(feature = "rocm")))]
#[allow(clippy::too_many_arguments)]
fn eval_launch_arg(
    arg: &LaunchArg,
    run: &Run<'_>,
    call: &BoundCall,
    slots: Option<&SlotNames>,
    offset_rows: u32,
    live_rows: u32,
    bucket_rows: u32,
    scratch_ptr: u64,
    zeroed_ptr: u64,
) -> std::result::Result<(u64, crate::device::graph::PatchParam), KernelError> {
    use crate::device::graph::PatchParam;
    match arg {
        LaunchArg::InPtr {
            slot,
            offset_by_window,
        } => {
            let Some(vid) = find_in_slot(call, slots, slot) else {
                return Ok((0, PatchParam::Fixed8(0u64.to_le_bytes())));
            };
            if *offset_by_window {
                let t = run.fire_wide(vid);
                let bpe = poem_compiler::arena::elem_bytes(t.dtype).unwrap_or(2);
                let row_bytes = u64::from(t.width) * bpe;
                let ptr = t.ptr.wrapping_add(u64::from(offset_rows) * row_bytes);
                Ok((
                    ptr,
                    PatchParam::OffsetPtr {
                        base: t.ptr,
                        row_stride_bytes: row_bytes,
                    },
                ))
            } else {
                let t = run.tensor(vid);
                Ok((t.ptr, PatchParam::Fixed8(t.ptr.to_le_bytes())))
            }
        }
        LaunchArg::OutPtr {
            slot,
            offset_by_window,
        } => {
            let Some(vid) = find_out_slot(call, slots, slot) else {
                return Ok((0, PatchParam::Fixed8(0u64.to_le_bytes())));
            };
            if *offset_by_window {
                let t = run.fire_wide(vid);
                let bpe = poem_compiler::arena::elem_bytes(t.dtype).unwrap_or(2);
                let row_bytes = u64::from(t.width) * bpe;
                let ptr = t.ptr.wrapping_add(u64::from(offset_rows) * row_bytes);
                Ok((
                    ptr,
                    PatchParam::OffsetPtr {
                        base: t.ptr,
                        row_stride_bytes: row_bytes,
                    },
                ))
            } else {
                let t = run.tensor(vid);
                Ok((t.ptr, PatchParam::Fixed8(t.ptr.to_le_bytes())))
            }
        }
        LaunchArg::LiveRows => Ok((u64::from(live_rows), PatchParam::LiveRows)),
        LaunchArg::BucketRows => Ok((
            u64::from(bucket_rows),
            PatchParam::Fixed4(bucket_rows.to_le_bytes()),
        )),
        LaunchArg::DeviceWindowPtr => Ok((0, PatchParam::Fixed8(0u64.to_le_bytes()))),
        LaunchArg::Attr { name } => match find_attr(call, slots, name) {
            Some(BoundAttr::U32(v)) => Ok((u64::from(*v), PatchParam::Fixed4(v.to_le_bytes()))),
            Some(BoundAttr::I32(v)) => {
                Ok((u64::from(*v as u32), PatchParam::Fixed4(v.to_le_bytes())))
            }
            Some(BoundAttr::F32(v)) => {
                let bits = v.to_bits();
                Ok((u64::from(bits), PatchParam::Fixed4(bits.to_le_bytes())))
            }
            Some(BoundAttr::Bool(b)) => {
                let v = u32::from(*b);
                Ok((u64::from(v), PatchParam::Fixed4(v.to_le_bytes())))
            }
            _ => Ok((0, PatchParam::Fixed4(0u32.to_le_bytes()))),
        },
        LaunchArg::Cols { slot } => {
            let w = find_any_slot(call, slots, slot).map_or(0, |v| run.tensor(v).width);
            Ok((u64::from(w), PatchParam::Fixed4(w.to_le_bytes())))
        }
        LaunchArg::Stride { slot } => {
            let w = find_any_slot(call, slots, slot).map_or(0, |v| run.tensor(v).width);
            Ok((u64::from(w), PatchParam::Fixed4(w.to_le_bytes())))
        }
        LaunchArg::ScratchPtr => Ok((scratch_ptr, PatchParam::Fixed8(scratch_ptr.to_le_bytes()))),
        LaunchArg::ZeroedScratchPtr => Ok((zeroed_ptr, PatchParam::Fixed8(zeroed_ptr.to_le_bytes()))),
        LaunchArg::NullPtr => Ok((0, PatchParam::Fixed8(0u64.to_le_bytes()))),
        LaunchArg::ConstU32(v) => Ok((u64::from(*v), PatchParam::Fixed4(v.to_le_bytes()))),
        LaunchArg::ConstI32(v) => Ok((u64::from(*v as u32), PatchParam::Fixed4(v.to_le_bytes()))),
        LaunchArg::ConstF32(v) => {
            let bits = v.to_bits();
            Ok((u64::from(bits), PatchParam::Fixed4(bits.to_le_bytes())))
        }
        LaunchArg::ConstU64(v) => Ok((*v, PatchParam::Fixed8(v.to_le_bytes()))),
    }
}
