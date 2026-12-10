//! Stable C-ABI contract for Layer-2 drop-in kernels (`PieKernelVtable`) and
//! borrowed engine runtime handles (`PieBackendHandles`).
//!
//! Both consolidated shipped packs (`pie-kernels-{cuda,rocm,metal}` compiled as
//! `cdylib` or static `rlib` on `wasm32`/iOS/single-binary builds) and external
//! C++/CUDA/Mirage/FlashInfer `.so` drop-ins under `$PIE_HOME/kernels/` expose
//! the exact same `#[repr(C)]` [`PieKernelVtable`].
//!
//! Safety & Isolation guarantees:
//! 1. **ABI Version & Struct-Size Handshake**: every vtable stamps
//!    [`PIE_KERNEL_ABI_VERSION`] and `size_of::<PieKernelVtable>()`.
//! 2. **Symbol Isolation**: Unix `.so`/`.dylib` drops load strictly via
//!    `dlopen(path, RTLD_NOW | RTLD_LOCAL)` so conflicting C++/CUTLASS/Mirage
//!    template symbols never collide across packs.
//! 3. **Zero Unwind Across FFI**: Rust pack exports wrap every callback in
//!    [`ffi_guard!`] (`std::panic::catch_unwind`), converting panics into
//!    [`PieStatus::Panic`].
//! 4. **Borrowed Engine Handles & Zero Post-Load Allocation**: engines keep
//!    ownership of streams, cuBLASLt handles, and communicators, lending
//!    read-only [`PieBackendHandles`] + pre-planned Arena scratch slices.

#![allow(unsafe_code)]

use core::ffi::{c_char, c_void};

pub mod loader;

pub use loader::{KernelPlugin, PluginError, PluginRegistry, StaticPackEntry};

/// Current binary ABI version of [`PieKernelVtable`].
pub const PIE_KERNEL_ABI_VERSION: u32 = 1;

/// Canonical status codes returned across the C-ABI boundary.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PieStatus {
    /// Kernel planned/prepared/enqueued successfully.
    Ok = 0,
    /// Dynamic realization declined this shape/batch; engine descends the
    /// laminar `Cover` tree (forbidden on `may_decline = false` covers).
    Declined = 1,
    /// Invalid or missing argument / null pointer / out-of-range slot.
    InvalidArg = 2,
    /// Unsupported dtype, alignment, architecture, or capability.
    Unsupported = 3,
    /// Underlying GPU driver / runtime error during enqueue.
    DeviceError = 4,
    /// Rust plugin panicked inside an FFI callback (caught by `catch_unwind`).
    Panic = 5,
    /// Incompatible `abi_version` or `struct_size` on `PieKernelVtable`.
    AbiMismatch = 6,
}

impl PieStatus {
    #[must_use]
    pub const fn from_raw(code: i32) -> Self {
        match code {
            0 => Self::Ok,
            1 => Self::Declined,
            2 => Self::InvalidArg,
            3 => Self::Unsupported,
            4 => Self::DeviceError,
            5 => Self::Panic,
            6 => Self::AbiMismatch,
            _ => Self::DeviceError,
        }
    }
}

/// Backend discriminant passed inside [`PieBackendHandles::backend_kind`].
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PieBackendKind {
    Cuda = 1,
    Rocm = 2,
    Metal = 3,
    Vulkan = 4,
    Wgpu = 5,
    Xla = 6,
    Cerebras = 7,
}

/// Stable C-ABI dtype codes matching `poem_ir::Dtype`.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PieDtype {
    Unknown = 0,
    F32 = 1,
    F16 = 2,
    Bf16 = 3,
    Fp8E4m3 = 4,
    Fp8E5m2 = 5,
    I32 = 6,
    I64 = 7,
    U8 = 8,
    U32 = 9,
    U4g64 = 10,
    Mxfp4 = 11,
    Nvfp4 = 12,
    Bool = 13,
}

/// Tensor flags on [`PieTensorView::flags`].
pub const PIE_TENSOR_FLAG_ABSENT: u32 = 1 << 0;
pub const PIE_TENSOR_FLAG_CONTIGUOUS: u32 = 1 << 1;
pub const PIE_TENSOR_FLAG_WEIGHT: u32 = 1 << 2;
pub const PIE_TENSOR_FLAG_MUTABLE: u32 = 1 << 3;
pub const PIE_TENSOR_FLAG_BANK: u32 = 1 << 4;

/// Borrowed device tensor view passed across the C-ABI boundary.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PieTensorView {
    /// Device base address (0 when absent).
    pub ptr: u64,
    /// Auxiliary plane pointer (e.g. quantized weight scales / exponent plane, or 0).
    pub aux_ptr: u64,
    /// Secondary auxiliary plane pointer (e.g. quantized biases / global scales, or 0).
    pub aux2_ptr: u64,
    /// Logical row count (or bucket rows during graph capture).
    pub rows: u32,
    /// Logical column width (elements per row).
    pub cols: u32,
    /// Row stride in elements (`cols` when contiguous).
    pub stride_rows: u64,
    /// [`PieDtype`] discriminant.
    pub dtype: u32,
    /// Bitmask of `PIE_TENSOR_FLAG_*`.
    pub flags: u32,
}

impl PieTensorView {
    #[must_use]
    pub const fn absent() -> Self {
        Self {
            ptr: 0,
            aux_ptr: 0,
            aux2_ptr: 0,
            rows: 0,
            cols: 0,
            stride_rows: 0,
            dtype: PieDtype::Unknown as u32,
            flags: PIE_TENSOR_FLAG_ABSENT,
        }
    }

    #[must_use]
    pub const fn is_absent(&self) -> bool {
        (self.flags & PIE_TENSOR_FLAG_ABSENT) != 0 || self.ptr == 0
    }
}

/// Discriminant for [`PieAttr::tag`].
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PieAttrTag {
    None = 0,
    Bool = 1,
    U32 = 2,
    I32 = 3,
    F32 = 4,
    Str = 5,
}

/// Positional attribute from a canonical `BoundCall` marshaled across C-ABI.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PieAttr {
    /// [`PieAttrTag`] discriminant.
    pub tag: u32,
    /// String byte length when `tag == PieAttrTag::Str` (0 otherwise).
    pub str_len: u32,
    /// Payload bits (`bool` as 0/1, `u32`, `i32` sign-extended, `f32::to_bits()`).
    pub bits: u64,
    /// UTF-8 pointer (not required to be NUL-terminated) when `tag == Str`, else null.
    pub str_ptr: *const c_char,
}

impl PieAttr {
    #[must_use]
    pub const fn none() -> Self {
        Self {
            tag: PieAttrTag::None as u32,
            str_len: 0,
            bits: 0,
            str_ptr: core::ptr::null(),
        }
    }

    #[must_use]
    pub const fn from_bool(v: bool) -> Self {
        Self {
            tag: PieAttrTag::Bool as u32,
            str_len: 0,
            bits: v as u64,
            str_ptr: core::ptr::null(),
        }
    }

    #[must_use]
    pub const fn from_u32(v: u32) -> Self {
        Self {
            tag: PieAttrTag::U32 as u32,
            str_len: 0,
            bits: v as u64,
            str_ptr: core::ptr::null(),
        }
    }

    #[must_use]
    pub const fn from_i32(v: i32) -> Self {
        Self {
            tag: PieAttrTag::I32 as u32,
            str_len: 0,
            bits: v as i64 as u64,
            str_ptr: core::ptr::null(),
        }
    }

    #[must_use]
    pub fn from_f32(v: f32) -> Self {
        Self {
            tag: PieAttrTag::F32 as u32,
            str_len: 0,
            bits: u64::from(v.to_bits()),
            str_ptr: core::ptr::null(),
        }
    }

    #[must_use]
    pub const fn from_str_parts(ptr: *const c_char, len: u32) -> Self {
        Self {
            tag: PieAttrTag::Str as u32,
            str_len: len,
            bits: 0,
            str_ptr: ptr,
        }
    }

    #[must_use]
    pub const fn as_bool(&self) -> Option<bool> {
        if self.tag == PieAttrTag::Bool as u32 {
            Some(self.bits != 0)
        } else {
            None
        }
    }

    #[must_use]
    pub const fn as_u32(&self) -> Option<u32> {
        if self.tag == PieAttrTag::U32 as u32 {
            Some(self.bits as u32)
        } else {
            None
        }
    }

    #[must_use]
    pub const fn as_i32(&self) -> Option<i32> {
        if self.tag == PieAttrTag::I32 as u32 {
            Some(self.bits as i32)
        } else {
            None
        }
    }

    #[must_use]
    pub fn as_f32(&self) -> Option<f32> {
        if self.tag == PieAttrTag::F32 as u32 {
            Some(f32::from_bits(self.bits as u32))
        } else {
            None
        }
    }
}

/// Borrowed read-only collective communicator handles owned by the engine /
/// `transport` crate (for fused `AllReduce+RMSNorm`, `AG+GEMM`, and intra-node EP).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PieCommView {
    pub rank: u32,
    pub world_size: u32,
    /// Borrowed `ncclComm_t` / `rcclComm_t` (or null when single-rank).
    pub nccl_comm: *mut c_void,
    /// Array of `world_size` IPC peer staging device pointers (or null).
    pub peer_stage_ptrs: *const u64,
    /// Array of `world_size` IPC peer signal device pointers (or null).
    pub peer_signal_ptrs: *const u64,
    /// Optional NVLS multicast base pointer (0 when unavailable).
    pub nvls_mc_ptr: u64,
}

impl Default for PieCommView {
    fn default() -> Self {
        Self {
            rank: 0,
            world_size: 1,
            nccl_comm: core::ptr::null_mut(),
            peer_stage_ptrs: core::ptr::null(),
            peer_signal_ptrs: core::ptr::null(),
            nvls_mc_ptr: 0,
        }
    }
}

/// Borrowed read-only engine handles lent to Layer-2 kernels during `plan()`,
/// `prepare()`, and `enqueue()`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PieBackendHandles {
    /// [`PieBackendKind`] discriminant.
    pub backend_kind: u32,
    /// Device ordinal (0-based).
    pub device_ordinal: i32,
    /// Architecture code (`major * 10 + minor`, e.g. `89` for `sm_89`, `94` for `gfx94x`).
    pub sm_arch: u32,
    /// Multiprocessor / CU / core count.
    pub num_sms: u32,
    /// Active execution stream (`cudaStream_t`, `hipStream_t`, `id<MTLComputeCommandEncoder>`, etc.).
    pub stream: *mut c_void,
    /// Borrowed `cublasLtHandle_t` / `hipblasLtHandle_t` (or null).
    pub cublaslt_handle: *mut c_void,
    /// Borrowed backend device properties struct (or null).
    pub device_props: *const c_void,
    /// Borrowed collective view (null when single-rank / no collective).
    pub comm_view: *const PieCommView,
}

impl Default for PieBackendHandles {
    fn default() -> Self {
        Self {
            backend_kind: PieBackendKind::Cuda as u32,
            device_ordinal: 0,
            sm_arch: 0,
            num_sms: 0,
            stream: core::ptr::null_mut(),
            cublaslt_handle: core::ptr::null_mut(),
            device_props: core::ptr::null(),
            comm_view: core::ptr::null(),
        }
    }
}

/// Phase-1 (`load()`-time) planning request sent to [`PieKernelVtable::plan`].
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PiePlanRequest {
    /// NUL-terminated cover symbol name (e.g. `"fused.rmsnorm"`).
    pub symbol: *const c_char,
    /// Matched `BoundCall::alt` index.
    pub alt: u8,
    pub _pad: [u8; 3],
    pub n_ins: u32,
    pub ins: *const PieTensorView,
    pub n_outs: u32,
    pub outs: *const PieTensorView,
    pub n_attrs: u32,
    pub attrs: *const PieAttr,
    /// Maximum token bucket rows this shard will serve.
    pub max_bucket_rows: u32,
    /// Borrowed engine runtime handles.
    pub handles: *const PieBackendHandles,
}

/// Phase-1 (`load()`-time) planning response returned by [`PieKernelVtable::plan`].
///
/// All scratch and plan buffers declared here are statically carved before
/// serving begins — **0 bytes** are allocated after `load()`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PiePlanResult {
    /// Ephemeral per-cover scratch bytes (`[cover.start .. cover.end]` in Arena).
    pub ephemeral_scratch_bytes: u64,
    /// Load-time zeroed scratch bytes (e.g. Split-K locks).
    pub zeroed_scratch_bytes: u64,
    /// Step-scoped pinned host staging bytes for `prepare()`.
    pub step_plan_host_bytes: u64,
    /// Step-scoped device plan slab bytes copied once per step before graph replay.
    pub step_plan_device_bytes: u64,
    /// Deduplication key for step-scoped plans (`0` = no shared plan; non-zero
    /// shares one `prepare()` call and one H2D copy across all layers with the
    /// same key, e.g. FlashInfer/FA3/FA4/FlashMLA).
    pub shared_plan_key: u64,
    /// `1` if `enqueue()` is CUDA/HIP Graph capture-safe, `0` for `EagerOnly`.
    pub capture_safe: u8,
    /// `1` if `enqueue()` may return `PieStatus::Declined`, `0` if guaranteed total.
    pub may_decline: u8,
    pub _pad: [u8; 6],
    /// Opaque plugin-owned state handle passed to `prepare`/`enqueue`/`destroy`.
    pub user_handle: *mut c_void,
}

impl Default for PiePlanResult {
    fn default() -> Self {
        Self {
            ephemeral_scratch_bytes: 0,
            zeroed_scratch_bytes: 0,
            step_plan_host_bytes: 0,
            step_plan_device_bytes: 0,
            shared_plan_key: 0,
            capture_safe: 1,
            may_decline: 0,
            _pad: [0; 6],
            user_handle: core::ptr::null_mut(),
        }
    }
}

/// Phase-2 (step-begin, once per unique `shared_plan_key`) prepare context.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PiePrepareCtx {
    pub user_handle: *mut c_void,
    pub live_rows: u32,
    pub row_offset: u32,
    pub lanes: u32,
    pub lane_offset: u32,
    /// Pre-allocated pinned host buffer (`pinned_bytes` long) filled by `prepare()`.
    pub pinned_staging: *mut c_void,
    pub pinned_bytes: u64,
    pub handles: *const PieBackendHandles,
}

/// Phase-3 (graph-capture / eager fire) enqueue context passed to [`PieKernelVtable::enqueue`].
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PieEnqueueCtx {
    pub user_handle: *mut c_void,
    pub ins: *const PieTensorView,
    pub n_ins: u32,
    pub n_outs: u32,
    pub outs: *const PieTensorView,
    pub attrs: *const PieAttr,
    pub n_attrs: u32,
    /// Captured bucket row count (or live rows in eager mode).
    pub bucket_rows: u32,
    /// Live row count when running eager (`0` during graph capture — read
    /// `device_window_ptr` instead!).
    pub live_rows: u32,
    /// Row offset within the bucket (`0` during graph capture — read
    /// `device_window_ptr` instead!).
    pub row_offset: u32,
    /// Device pointer to `[live_rows, row_offset, lanes, lane_offset]` `u32[4]`
    /// updated before every graph replay (0 if eager without window struct).
    pub device_window_ptr: u64,
    /// Pre-carved ephemeral Arena scratch pointer (0 if `ephemeral_scratch_bytes == 0`).
    pub ephemeral_scratch_ptr: u64,
    pub ephemeral_scratch_bytes: u64,
    /// Pre-allocated zeroed scratch slab pointer (0 if `zeroed_scratch_bytes == 0`).
    pub zeroed_scratch_ptr: u64,
    pub zeroed_scratch_bytes: u64,
    /// Pre-allocated device plan slab populated from `prepare()` (0 if unused).
    pub device_plan_ptr: u64,
    pub device_plan_bytes: u64,
    /// Borrowed engine handles (`stream`, `cublaslt_handle`, `comm_view`).
    pub handles: *const PieBackendHandles,
}

pub type PiePlanFn = unsafe extern "C" fn(*const PiePlanRequest, *mut PiePlanResult) -> i32;
pub type PiePrepareFn = unsafe extern "C" fn(*const PiePrepareCtx) -> i32;
pub type PieEnqueueFn = unsafe extern "C" fn(*const PieEnqueueCtx) -> i32;
pub type PieDestroyFn = unsafe extern "C" fn(*mut c_void);

/// Canonical C-ABI vtable exported by every Layer-2 drop-in `.so` and
/// consolidated `pie-kernels-*` pack.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PieKernelVtable {
    /// Must equal [`PIE_KERNEL_ABI_VERSION`].
    pub abi_version: u32,
    /// Must equal `size_of::<PieKernelVtable>() as u32`.
    pub struct_size: u32,
    /// NUL-terminated human-readable plugin / kernel name.
    pub name: *const c_char,
    /// Optional Phase-1 load-time planner (declares static scratch & plan needs).
    pub plan: Option<PiePlanFn>,
    /// Optional Phase-2 step-begin host preparer (runs once per `shared_plan_key`).
    pub prepare: Option<PiePrepareFn>,
    /// Required Phase-3 device kernel launcher (`0` allocations permitted!).
    pub enqueue: PieEnqueueFn,
    /// Optional destructor freeing `PiePlanResult::user_handle` at unload.
    pub destroy: Option<PieDestroyFn>,
}

// SAFETY: `PieKernelVtable` holds immutable function pointers and a static C-string.
unsafe impl Send for PieKernelVtable {}
// SAFETY: `PieKernelVtable` is read-only after loading.
unsafe impl Sync for PieKernelVtable {}

impl PieKernelVtable {
    /// Expected `struct_size` for the current ABI version.
    pub const STRUCT_SIZE: u32 = core::mem::size_of::<Self>() as u32;

    /// Validates `abi_version`, `struct_size`, and `name` (non-null, non-empty UTF-8)
    /// before invoking any callback.
    pub fn validate(&self) -> Result<(), PluginError> {
        if self.abi_version != PIE_KERNEL_ABI_VERSION {
            return Err(PluginError::AbiVersionMismatch {
                expected: PIE_KERNEL_ABI_VERSION,
                found: self.abi_version,
            });
        }
        if self.struct_size != Self::STRUCT_SIZE {
            return Err(PluginError::StructSizeMismatch {
                expected: Self::STRUCT_SIZE,
                found: self.struct_size,
            });
        }
        if self.name.is_null() {
            return Err(PluginError::NullName);
        }
        // SAFETY: `PieKernelVtable::name` is required by the C-ABI contract to be
        // a NUL-terminated static C-string when non-null.
        let cstr = unsafe { core::ffi::CStr::from_ptr(self.name) };
        match cstr.to_str() {
            Ok(s) if !s.is_empty() => Ok(()),
            Ok(_) => Err(PluginError::EmptyName),
            Err(_) => Err(PluginError::InvalidNameUtf8),
        }
    }
}

/// Export entrypoint signature for a drop-in `.so` or static pack symbol:
/// `extern "C" fn() -> *const PieKernelVtable`.
pub type PieVtableEntryFn = unsafe extern "C" fn() -> *const PieKernelVtable;

/// Wraps a Rust FFI callback body in [`std::panic::catch_unwind`], converting
/// any unwind into [`PieStatus::Panic`] so a Rust panic never crosses `extern "C"`.
#[macro_export]
macro_rules! ffi_guard {
    ($body:expr) => {{
        match ::std::panic::catch_unwind(::std::panic::AssertUnwindSafe(|| -> $crate::PieStatus {
            $body
        })) {
            Ok(status) => status as i32,
            Err(_) => $crate::PieStatus::Panic as i32,
        }
    }};
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ffi_guard_catches_panics_and_returns_panic_status() {
        let ok = ffi_guard!(PieStatus::Ok);
        assert_eq!(PieStatus::from_raw(ok), PieStatus::Ok);

        let panicked = ffi_guard!({
            panic!("simulated kernel bug");
        });
        assert_eq!(PieStatus::from_raw(panicked), PieStatus::Panic);
    }

    #[test]
    fn vtable_validation_rejects_version_or_size_mismatch() {
        unsafe extern "C" fn noop_enqueue(_: *const PieEnqueueCtx) -> i32 {
            PieStatus::Ok as i32
        }
        let good = PieKernelVtable {
            abi_version: PIE_KERNEL_ABI_VERSION,
            struct_size: PieKernelVtable::STRUCT_SIZE,
            name: c"test_kernel".as_ptr(),
            plan: None,
            prepare: None,
            enqueue: noop_enqueue,
            destroy: None,
        };
        assert!(good.validate().is_ok());

        let bad_ver = PieKernelVtable {
            abi_version: 99,
            ..good
        };
        assert!(matches!(
            bad_ver.validate(),
            Err(PluginError::AbiVersionMismatch {
                expected: PIE_KERNEL_ABI_VERSION,
                found: 99
            })
        ));

        let bad_sz = PieKernelVtable {
            struct_size: 4,
            ..good
        };
        assert!(matches!(
            bad_sz.validate(),
            Err(PluginError::StructSizeMismatch { .. })
        ));

        let null_name = PieKernelVtable {
            name: core::ptr::null(),
            ..good
        };
        assert!(matches!(null_name.validate(), Err(PluginError::NullName)));

        let empty_name = PieKernelVtable {
            name: c"".as_ptr(),
            ..good
        };
        assert!(matches!(empty_name.validate(), Err(PluginError::EmptyName)));
    }
}
