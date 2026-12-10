//! `RTLD_NOW | RTLD_LOCAL` shared-library plugin loader + static `rlib` pack
//! registry (for `wasm32`, iOS, and single-binary builds).

use std::collections::HashMap;
#[cfg(unix)]
use std::ffi::CString;
use std::ffi::{CStr, c_void};
use std::path::Path;
use std::sync::Arc;

use thiserror::Error;

#[cfg(unix)]
use crate::PieVtableEntryFn;
use crate::{
    PieEnqueueCtx, PieKernelVtable, PiePlanRequest, PiePlanResult, PiePrepareCtx, PieStatus,
};

#[derive(Debug, Error)]
pub enum PluginError {
    #[error("plugin path `{0}` contains an interior NUL byte")]
    InvalidPath(String),
    #[error("plugin entry symbol `{0}` contains an interior NUL byte")]
    InvalidSymbol(String),
    #[error("dlopen({path}) failed: {detail}")]
    DlopenFailed { path: String, detail: String },
    #[error("dlsym({symbol}) in {path} failed: {detail}")]
    DlsymFailed {
        path: String,
        symbol: String,
        detail: String,
    },
    #[error("plugin `{symbol}` returned a null PieKernelVtable pointer")]
    NullVtable { symbol: String },
    #[error(
        "PieKernelVtable ABI version mismatch: engine expects {expected}, plugin reports {found}"
    )]
    AbiVersionMismatch { expected: u32, found: u32 },
    #[error(
        "PieKernelVtable struct_size mismatch: engine expects {expected} B, plugin reports {found} B"
    )]
    StructSizeMismatch { expected: u32, found: u32 },
    #[error("PieKernelVtable name pointer is null")]
    NullName,
    #[error("PieKernelVtable name is empty")]
    EmptyName,
    #[error("PieKernelVtable name is not valid UTF-8")]
    InvalidNameUtf8,
    #[error(
        "dynamic `.so` plugin loading is unsupported on this target (`wasm32`/non-unix); link statically via rlib"
    )]
    DynamicLoadingUnsupported,
}

/// Backing lifetime for a loaded [`KernelPlugin`] — either an `RTLD_LOCAL`
/// OS dynamic library handle or a statically linked `'static` vtable.
enum PluginBacking {
    Static,
    #[cfg(unix)]
    Dynamic {
        handle: *mut c_void,
    },
}

// SAFETY: OS dlopen handles are process-global opaque pointers closed on Drop.
unsafe impl Send for PluginBacking {}
// SAFETY: OS dlopen handles are only read while alive and closed on final Drop.
unsafe impl Sync for PluginBacking {}

impl Drop for PluginBacking {
    fn drop(&mut self) {
        #[cfg(unix)]
        if let PluginBacking::Dynamic { handle } = *self
            && !handle.is_null()
        {
            // SAFETY: `handle` was returned by `dlopen` and is owned exclusively by this `Arc`.
            unsafe {
                libc::dlclose(handle);
            }
        }
    }
}

/// Validated, isolated handle to a loaded Layer-2 kernel vtable.
///
/// Cloning is cheap (`Arc`-backed) and keeps the underlying `.so` mapped until
/// the last clone drops.
#[derive(Clone)]
pub struct KernelPlugin {
    vtable: PieKernelVtable,
    _backing: Arc<PluginBacking>,
}

impl std::fmt::Debug for KernelPlugin {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KernelPlugin")
            .field("name", &self.name())
            .field("abi_version", &self.vtable.abi_version)
            .field("has_plan", &self.vtable.plan.is_some())
            .field("has_prepare", &self.vtable.prepare.is_some())
            .finish()
    }
}

impl KernelPlugin {
    /// Wraps a statically linked [`PieKernelVtable`] (for consolidated `rlib`
    /// backend packs on `wasm32`, iOS, or single-binary builds).
    pub fn from_static(vtable: PieKernelVtable) -> Result<Self, PluginError> {
        vtable.validate()?;
        Ok(Self {
            vtable,
            _backing: Arc::new(PluginBacking::Static),
        })
    }

    /// Loads a `.so` / `.dylib` drop-in with `dlopen(path, RTLD_NOW | RTLD_LOCAL)`,
    /// resolves `entry_symbol` (either a `PieKernelVtable` static or a
    /// `PieVtableEntryFn` getter returning `*const PieKernelVtable`), and validates
    /// `abi_version` and `struct_size`.
    pub fn load_dynamic(path: &Path, entry_symbol: &str) -> Result<Self, PluginError> {
        #[cfg(unix)]
        {
            let path_str = path.to_string_lossy().into_owned();
            let c_path = CString::new(path_str.as_str())
                .map_err(|_| PluginError::InvalidPath(path_str.clone()))?;
            let c_sym = CString::new(entry_symbol)
                .map_err(|_| PluginError::InvalidSymbol(entry_symbol.to_owned()))?;

            // SAFETY: `c_path` is a valid NUL-terminated path. `RTLD_NOW | RTLD_LOCAL`
            // resolves all undefined symbols immediately and isolates C++/CUTLASS/Mirage
            // template symbols from the global namespace.
            let handle =
                unsafe { libc::dlopen(c_path.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
            if handle.is_null() {
                let detail = last_dlerror();
                return Err(PluginError::DlopenFailed {
                    path: path_str,
                    detail,
                });
            }
            let backing = Arc::new(PluginBacking::Dynamic { handle });

            // SAFETY: `handle` is live and owned by `backing`; `c_sym` is NUL-terminated.
            let sym_ptr = unsafe { libc::dlsym(handle, c_sym.as_ptr()) };
            if sym_ptr.is_null() {
                let detail = last_dlerror();
                return Err(PluginError::DlsymFailed {
                    path: path_str,
                    symbol: entry_symbol.to_owned(),
                    detail,
                });
            }

            // Support direct `extern "C" fn() -> *const PieKernelVtable` getter
            // (canonical C/Rust ABI convention, matching `so_plugin(entry = ...)`).
            // SAFETY: The drop-in contract specifies `entry_symbol` has type `PieVtableEntryFn`.
            let getter: PieVtableEntryFn = unsafe { core::mem::transmute(sym_ptr) };
            // SAFETY: Calling the validated exported getter.
            let vt_ptr = unsafe { getter() };
            if vt_ptr.is_null() {
                return Err(PluginError::NullVtable {
                    symbol: entry_symbol.to_owned(),
                });
            }
            // SAFETY: `vt_ptr` points to a static `PieKernelVtable` backed by `backing`.
            let vtable = unsafe { *vt_ptr };
            vtable.validate()?;
            Ok(Self {
                vtable,
                _backing: backing,
            })
        }
        #[cfg(not(unix))]
        {
            let _ = (path, entry_symbol);
            Err(PluginError::DynamicLoadingUnsupported)
        }
    }

    #[must_use]
    pub fn name(&self) -> &str {
        if self.vtable.name.is_null() {
            return "<unnamed>";
        }
        // SAFETY: `vtable.name` is a static NUL-terminated C string from the plugin.
        unsafe { CStr::from_ptr(self.vtable.name) }
            .to_str()
            .unwrap_or("<non-utf8>")
    }

    #[must_use]
    pub const fn vtable(&self) -> &PieKernelVtable {
        &self.vtable
    }

    /// Invokes Phase-1 `plan()` if exported, or returns a default zero-scratch plan.
    ///
    /// # Safety
    /// All pointers inside `req` must be valid for the duration of the call.
    pub unsafe fn plan(&self, req: &PiePlanRequest) -> Result<PiePlanResult, PieStatus> {
        let mut out = PiePlanResult::default();
        if let Some(plan_fn) = self.vtable.plan {
            // SAFETY: caller upholds `req` pointer validity; `out` is a live local.
            let code = unsafe { plan_fn(req, &raw mut out) };
            let status = PieStatus::from_raw(code);
            if status != PieStatus::Ok {
                return Err(status);
            }
        }
        Ok(out)
    }

    /// Invokes Phase-2 `prepare()` if exported.
    ///
    /// # Safety
    /// All pointers inside `ctx` must be valid for the duration of the call.
    pub unsafe fn prepare(&self, ctx: &PiePrepareCtx) -> PieStatus {
        match self.vtable.prepare {
            // SAFETY: caller upholds `ctx` pointer validity.
            Some(prepare_fn) => PieStatus::from_raw(unsafe { prepare_fn(ctx) }),
            None => PieStatus::Ok,
        }
    }

    /// Invokes Phase-3 `enqueue()`.
    ///
    /// # Safety
    /// All device/host pointers inside `ctx` must be valid for the active stream.
    pub unsafe fn enqueue(&self, ctx: &PieEnqueueCtx) -> PieStatus {
        // SAFETY: caller upholds `ctx` pointer validity.
        PieStatus::from_raw(unsafe { (self.vtable.enqueue)(ctx) })
    }

    /// Frees `user_handle` via the plugin's optional `destroy` callback.
    ///
    /// # Safety
    /// `user_handle` must have been returned by this plugin's `plan()` and not
    /// yet destroyed.
    pub unsafe fn destroy_handle(&self, user_handle: *mut c_void) {
        if !user_handle.is_null()
            && let Some(destroy_fn) = self.vtable.destroy
        {
            // SAFETY: caller guarantees unique ownership of `user_handle`.
            unsafe { destroy_fn(user_handle) };
        }
    }
}

/// Static registration entry for a consolidated `rlib` backend pack.
#[derive(Clone, Copy)]
pub struct StaticPackEntry {
    pub symbol: &'static str,
    pub vtable: PieKernelVtable,
}

/// Per-load registry mapping `(symbol, entry)` to validated [`KernelPlugin`]s.
#[derive(Default, Debug)]
pub struct PluginRegistry {
    by_symbol: HashMap<String, KernelPlugin>,
}

impl PluginRegistry {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a statically linked pack entry (overwriting any previous entry
    /// for `symbol`).
    pub fn register_static(&mut self, entry: StaticPackEntry) -> Result<(), PluginError> {
        let plugin = KernelPlugin::from_static(entry.vtable)?;
        self.by_symbol.insert(entry.symbol.to_owned(), plugin);
        Ok(())
    }

    /// Loads a dynamic `.so` plugin via `RTLD_NOW | RTLD_LOCAL` and registers it
    /// under `symbol`.
    pub fn load_and_register(
        &mut self,
        symbol: impl Into<String>,
        path: &Path,
        entry_symbol: &str,
    ) -> Result<&KernelPlugin, PluginError> {
        let sym = symbol.into();
        let plugin = KernelPlugin::load_dynamic(path, entry_symbol)?;
        self.by_symbol.insert(sym.clone(), plugin);
        Ok(&self.by_symbol[&sym])
    }

    #[must_use]
    pub fn get(&self, symbol: &str) -> Option<&KernelPlugin> {
        self.by_symbol.get(symbol)
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.by_symbol.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.by_symbol.is_empty()
    }
}

#[cfg(unix)]
fn last_dlerror() -> String {
    // SAFETY: `dlerror()` returns a thread-local C string (or null).
    let ptr = unsafe { libc::dlerror() };
    if ptr.is_null() {
        "unknown dynamic linker error".to_owned()
    } else {
        // SAFETY: `ptr` is non-null and NUL-terminated.
        unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{PIE_KERNEL_ABI_VERSION, PieBackendHandles, PieTensorView};

    unsafe extern "C" fn add_one_plan(_req: *const PiePlanRequest, out: *mut PiePlanResult) -> i32 {
        crate::ffi_guard!({
            // SAFETY: `out` is non-null by contract.
            let res = unsafe { &mut *out };
            res.ephemeral_scratch_bytes = 4096;
            res.shared_plan_key = 0x1234_5678;
            res.capture_safe = 1;
            PieStatus::Ok
        })
    }

    unsafe extern "C" fn add_one_enqueue(ctx: *const PieEnqueueCtx) -> i32 {
        crate::ffi_guard!({
            // SAFETY: `ctx` is non-null and points to valid host slices in this unit test.
            let c = unsafe { &*ctx };
            if c.n_ins != 1 || c.n_outs != 1 {
                return PieStatus::InvalidArg;
            }
            // SAFETY: `c.ins`/`c.outs` point to valid single-element views in this unit test.
            let inp = unsafe { &*c.ins };
            // SAFETY: `c.outs` points to a valid output view for this call.
            let out = unsafe { &*c.outs };
            let n = (inp.rows as usize) * (inp.cols as usize);
            // SAFETY: `inp.ptr` points to `n` host `f32` elements owned by the test.
            let src = unsafe { core::slice::from_raw_parts(inp.ptr as *const f32, n) };
            // SAFETY: `out.ptr` points to `n` non-overlapping mutable host `f32` elements.
            let dst = unsafe { core::slice::from_raw_parts_mut(out.ptr as *mut f32, n) };
            for (d, &s) in dst.iter_mut().zip(src) {
                *d = s + 1.0;
            }
            PieStatus::Ok
        })
    }

    #[test]
    fn static_plugin_registry_plans_and_enqueues() {
        let vt = PieKernelVtable {
            abi_version: PIE_KERNEL_ABI_VERSION,
            struct_size: PieKernelVtable::STRUCT_SIZE,
            name: c"test_add_one".as_ptr(),
            plan: Some(add_one_plan),
            prepare: None,
            enqueue: add_one_enqueue,
            destroy: None,
        };
        let mut reg = PluginRegistry::new();
        reg.register_static(StaticPackEntry {
            symbol: "custom.add_one",
            vtable: vt,
        })
        .expect("register static");
        let plugin = reg.get("custom.add_one").expect("lookup");
        assert_eq!(plugin.name(), "test_add_one");

        let handles = PieBackendHandles::default();
        let req = PiePlanRequest {
            symbol: c"custom.add_one".as_ptr(),
            alt: 0,
            _pad: [0; 3],
            n_ins: 0,
            ins: core::ptr::null(),
            n_outs: 0,
            outs: core::ptr::null(),
            n_attrs: 0,
            attrs: core::ptr::null(),
            max_bucket_rows: 16,
            handles: &handles,
        };
        // SAFETY: `req` references valid stack data.
        // SAFETY: `req` holds valid pointers and null-terminated symbol name for the duration of `plan`.
        let plan = unsafe { plugin.plan(&req) }.expect("plan ok");
        assert_eq!(plan.ephemeral_scratch_bytes, 4096);
        assert_eq!(plan.shared_plan_key, 0x1234_5678);

        let src = [1.0f32, 2.0, 3.0, 4.0];
        let mut dst = [0.0f32; 4];
        let in_v = PieTensorView {
            ptr: src.as_ptr() as u64,
            aux_ptr: 0,
            aux2_ptr: 0,
            rows: 1,
            cols: 4,
            stride_rows: 4,
            dtype: crate::PieDtype::F32 as u32,
            flags: crate::PIE_TENSOR_FLAG_CONTIGUOUS,
        };
        let out_v = PieTensorView {
            ptr: dst.as_mut_ptr() as u64,
            aux_ptr: 0,
            aux2_ptr: 0,
            rows: 1,
            cols: 4,
            stride_rows: 4,
            dtype: crate::PieDtype::F32 as u32,
            flags: crate::PIE_TENSOR_FLAG_CONTIGUOUS | crate::PIE_TENSOR_FLAG_MUTABLE,
        };
        let ctx = PieEnqueueCtx {
            user_handle: core::ptr::null_mut(),
            ins: &in_v,
            n_ins: 1,
            n_outs: 1,
            outs: &out_v,
            attrs: core::ptr::null(),
            n_attrs: 0,
            bucket_rows: 1,
            live_rows: 1,
            row_offset: 0,
            device_window_ptr: 0,
            ephemeral_scratch_ptr: 0,
            ephemeral_scratch_bytes: 0,
            zeroed_scratch_ptr: 0,
            zeroed_scratch_bytes: 0,
            device_plan_ptr: 0,
            device_plan_bytes: 0,
            handles: &handles,
        };
        // SAFETY: `ctx` points to valid stack buffers.
        // SAFETY: `ctx` references live stack input/output slices and handles for this call.
        assert_eq!(unsafe { plugin.enqueue(&ctx) }, PieStatus::Ok);
        assert_eq!(dst, [2.0, 3.0, 4.0, 5.0]);
    }

    #[cfg(unix)]
    #[test]
    fn dlopen_rtld_local_loads_c_so_and_validates_header_layout() {
        use std::process::Command;

        let dir = std::env::temp_dir().join(format!("pie-abi-so-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        let c_file = dir.join("plugin.c");
        let so_file = dir.join("libtest_plugin.so");
        let include_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("include");

        let c_src = r#"
#include "pie_kernel_abi.h"
#include <stddef.h>

static int32_t my_plan(const PiePlanRequest* req, PiePlanResult* out) {
    (void)req;
    out->ephemeral_scratch_bytes = 2048;
    out->zeroed_scratch_bytes = 256;
    out->capture_safe = 1;
    out->may_decline = 0;
    return PIE_STATUS_OK;
}

static int32_t my_enqueue(const PieEnqueueCtx* ctx) {
    if (ctx->n_ins != 1 || ctx->n_outs != 1) return PIE_STATUS_INVALID_ARG;
    const float* x = (const float*)(uintptr_t)ctx->ins[0].ptr;
    float* y = (float*)(uintptr_t)ctx->outs[0].ptr;
    uint32_t n = ctx->ins[0].rows * ctx->ins[0].cols;
    float scale = 1.0f;
    if (ctx->n_attrs >= 1 && ctx->attrs[0].tag == PIE_ATTR_F32) {
        uint32_t bits = (uint32_t)ctx->attrs[0].bits;
        __builtin_memcpy(&scale, &bits, sizeof(float));
    }
    for (uint32_t i = 0; i < n; ++i) {
        y[i] = x[i] * scale;
    }
    return PIE_STATUS_OK;
}

static const PieKernelVtable VTABLE = {
    .abi_version = PIE_KERNEL_ABI_VERSION,
    .struct_size = (uint32_t)sizeof(PieKernelVtable),
    .name = "c_scale_plugin",
    .plan = my_plan,
    .prepare = NULL,
    .enqueue = my_enqueue,
    .destroy = NULL,
};

const PieKernelVtable* pie_test_vtable(void) {
    return &VTABLE;
}
"#;
        std::fs::write(&c_file, c_src).expect("write c");
        let status = Command::new("cc")
            .args([
                "-shared",
                "-fPIC",
                "-O2",
                "-I",
                include_dir.to_str().unwrap(),
                c_file.to_str().unwrap(),
                "-o",
                so_file.to_str().unwrap(),
            ])
            .status();
        let Ok(st) = status else {
            eprintln!("skipping C .so test: no cc compiler on PATH");
            let _ = std::fs::remove_dir_all(&dir);
            return;
        };
        assert!(st.success(), "cc failed to compile C test plugin");

        let plugin =
            KernelPlugin::load_dynamic(&so_file, "pie_test_vtable").expect("dlopen C plugin");
        assert_eq!(plugin.name(), "c_scale_plugin");

        let handles = PieBackendHandles::default();
        let req = PiePlanRequest {
            symbol: c"custom.c_scale".as_ptr(),
            alt: 0,
            _pad: [0; 3],
            n_ins: 0,
            ins: core::ptr::null(),
            n_outs: 0,
            outs: core::ptr::null(),
            n_attrs: 0,
            attrs: core::ptr::null(),
            max_bucket_rows: 16,
            handles: &handles,
        };
        // SAFETY: `req` holds valid pointers and null-terminated symbol name for the duration of `plan`.
        let plan = unsafe { plugin.plan(&req) }.expect("plan ok");
        assert_eq!(plan.ephemeral_scratch_bytes, 2048);
        assert_eq!(plan.zeroed_scratch_bytes, 256);

        let src = [2.0f32, -3.0, 4.5, 0.5];
        let mut dst = [0.0f32; 4];
        let in_v = PieTensorView {
            ptr: src.as_ptr() as u64,
            aux_ptr: 0,
            aux2_ptr: 0,
            rows: 1,
            cols: 4,
            stride_rows: 4,
            dtype: crate::PieDtype::F32 as u32,
            flags: crate::PIE_TENSOR_FLAG_CONTIGUOUS,
        };
        let out_v = PieTensorView {
            ptr: dst.as_mut_ptr() as u64,
            aux_ptr: 0,
            aux2_ptr: 0,
            rows: 1,
            cols: 4,
            stride_rows: 4,
            dtype: crate::PieDtype::F32 as u32,
            flags: crate::PIE_TENSOR_FLAG_CONTIGUOUS | crate::PIE_TENSOR_FLAG_MUTABLE,
        };
        let attr = crate::PieAttr::from_f32(3.0);
        let ctx = PieEnqueueCtx {
            user_handle: core::ptr::null_mut(),
            ins: &in_v,
            n_ins: 1,
            n_outs: 1,
            outs: &out_v,
            attrs: &attr,
            n_attrs: 1,
            bucket_rows: 1,
            live_rows: 1,
            row_offset: 0,
            device_window_ptr: 0,
            ephemeral_scratch_ptr: 0,
            ephemeral_scratch_bytes: 0,
            zeroed_scratch_ptr: 0,
            zeroed_scratch_bytes: 0,
            device_plan_ptr: 0,
            device_plan_bytes: 0,
            handles: &handles,
        };
        // SAFETY: `ctx` references live stack input/output slices and handles for this call.
        assert_eq!(unsafe { plugin.enqueue(&ctx) }, PieStatus::Ok);
        assert_eq!(dst, [6.0, -9.0, 13.5, 1.5]);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
