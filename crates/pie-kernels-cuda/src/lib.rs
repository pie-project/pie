//! Consolidated CUDA kernel pack exposing [`PieKernelVtable`] C-ABI entries
//! (`cdylib` + static `rlib`, N6.2).
//!
//! Every entry borrows engine handles (`stream`, `cublaslt_handle`, `comm_view`)
//! strictly through [`PieBackendHandles`] and wraps its body in [`ffi_guard!`]
//! so zero Rust panics ever unwind across FFI.

#![allow(unsafe_code)]

use core::ffi::c_char;

use dtype::Dtype;
use kernels_cuda::{Ctx, Tensor};
use pie_kernel_abi::loader::StaticPackEntry;
use pie_kernel_abi::{
    PIE_KERNEL_ABI_VERSION, PieAttr, PieBackendHandles, PieBackendKind, PieDtype, PieEnqueueCtx,
    PieKernelVtable, PieStatus, PieTensorView, ffi_guard,
};

fn map_pie_dtype(raw: u32) -> Option<Dtype> {
    if raw == PieDtype::Bf16 as u32 {
        Some(Dtype::Bf16)
    } else if raw == PieDtype::F16 as u32 {
        Some(Dtype::F16)
    } else if raw == PieDtype::F32 as u32 {
        Some(Dtype::F32)
    } else if raw == PieDtype::I32 as u32 {
        Some(Dtype::I32)
    } else if raw == PieDtype::U32 as u32 {
        Some(Dtype::U32)
    } else if raw == PieDtype::I64 as u32 {
        Some(Dtype::I64)
    } else if raw == PieDtype::U8 as u32 {
        Some(Dtype::U8)
    } else if raw == PieDtype::Fp8E4m3 as u32 {
        Some(Dtype::E4m3)
    } else if raw == PieDtype::Fp8E5m2 as u32 {
        Some(Dtype::E5m2)
    } else if raw == PieDtype::Bool as u32 {
        Some(Dtype::Bool)
    } else {
        None
    }
}

unsafe fn slice_of<'a, T>(ptr: *const T, len: u32) -> &'a [T] {
    if ptr.is_null() || len == 0 {
        &[]
    } else {
        // SAFETY: caller guarantees `ptr` points to `len` valid elements.
        unsafe { core::slice::from_raw_parts(ptr, len as usize) }
    }
}

fn view_to_tensor(v: &PieTensorView, rows_override: Option<u32>, row_offset: u32) -> Option<Tensor> {
    if v.is_absent() {
        return None;
    }
    let dt = map_pie_dtype(v.dtype)?;
    let rows = rows_override.unwrap_or(v.rows);
    let bpe: u64 = match dt {
        Dtype::Bf16 | Dtype::F16 | Dtype::I16 | Dtype::U16 => 2,
        Dtype::F32 | Dtype::I32 | Dtype::U32 => 4,
        Dtype::I64 | Dtype::U64 => 8,
        _ => 1,
    };
    let ptr = v.ptr.wrapping_add(u64::from(row_offset) * v.stride_rows * bpe);
    Some(Tensor::new(ptr, rows, v.cols, dt))
}

enum BorrowedCtx<'a> {
    Borrowed(&'a Ctx),
    Owned(Box<Ctx>),
}

impl core::ops::Deref for BorrowedCtx<'_> {
    type Target = Ctx;
    fn deref(&self) -> &Ctx {
        match self {
            Self::Borrowed(c) => c,
            Self::Owned(c) => c,
        }
    }
}

unsafe fn borrowed_ctx<'a>(
    handles: &'a PieBackendHandles,
    device_window_ptr: u64,
) -> Option<BorrowedCtx<'a>> {
    if handles.backend_kind != PieBackendKind::Cuda as u32 || handles.stream.is_null() {
        return None;
    }
    if !handles.device_props.is_null() {
        // SAFETY: `engine-cuda` passes `&kernels_cuda::Ctx` via `device_props`
        // for the synchronous duration of `enqueue()`.
        return Some(BorrowedCtx::Borrowed(unsafe {
            &*handles.device_props.cast::<Ctx>()
        }));
    }
    // SAFETY: `handles.stream` is a live CUDA stream lent for this enqueue call.
    let mut ctx = unsafe { Ctx::on(handles.stream) };
    if !handles.cublaslt_handle.is_null() {
        // SAFETY: `handles.cublaslt_handle` is a live cuBLAS handle lent for this call.
        ctx = unsafe { ctx.with_cublas(handles.cublaslt_handle) };
    }
    if device_window_ptr != 0 {
        ctx.arm_stage(device_window_ptr);
    }
    Some(BorrowedCtx::Owned(Box::new(ctx)))
}

/// Row override for `view_to_tensor`: when a CUDA Graph stage window is armed
/// (`device_window_ptr != 0`), preserve the tensor view's carved bucket rows
/// (`None`) so the captured grid covers the entire bucket while `win` clamps
/// live rows dynamically at replay time.
const fn staged_rows(ctx: &PieEnqueueCtx) -> Option<u32> {
    if ctx.device_window_ptr != 0 {
        None
    } else {
        Some(ctx.live_rows)
    }
}

type UnpackedCtx<'a> = (
    &'a PieEnqueueCtx,
    BorrowedCtx<'a>,
    &'a [PieTensorView],
    &'a [PieTensorView],
    &'a [PieAttr],
);

unsafe fn unpack_ctx<'a>(raw: *const PieEnqueueCtx) -> Result<UnpackedCtx<'a>, PieStatus> {
    if raw.is_null() {
        return Err(PieStatus::InvalidArg);
    }
    // SAFETY: caller passes a valid `PieEnqueueCtx` pointer.
    let ctx = unsafe { &*raw };
    if ctx.handles.is_null() {
        return Err(PieStatus::InvalidArg);
    }
    // SAFETY: `ctx.handles` is non-null by check above.
    let handles = unsafe { &*ctx.handles };
    // SAFETY: `handles` carries a live CUDA stream (and optional `&Ctx`) lent for this call.
    let kctx =
        unsafe { borrowed_ctx(handles, ctx.device_window_ptr) }.ok_or(PieStatus::InvalidArg)?;
    // SAFETY: `ctx.ins` points to `ctx.n_ins` initialized tensor views.
    let ins = unsafe { slice_of(ctx.ins, ctx.n_ins) };
    // SAFETY: `ctx.outs` points to `ctx.n_outs` initialized tensor views.
    let outs = unsafe { slice_of(ctx.outs, ctx.n_outs) };
    // SAFETY: `ctx.attrs` points to `ctx.n_attrs` initialized attributes.
    let attrs = unsafe { slice_of(ctx.attrs, ctx.n_attrs) };
    Ok((ctx, kctx, ins, outs, attrs))
}

// ============================================================================
// 1. fused.rmsnorm
// ============================================================================

unsafe extern "C" fn enqueue_rmsnorm(raw: *const PieEnqueueCtx) -> i32 {
    ffi_guard!({
        // SAFETY: `raw` is the C-ABI enqueue context pointer passed by the engine.
        let Ok((ctx, kctx, ins, outs, attrs)) = (unsafe { unpack_ctx(raw) }) else {
            return PieStatus::InvalidArg;
        };
        if ctx.live_rows == 0 {
            return PieStatus::Ok;
        }
        let rows = staged_rows(ctx);
        let (Some(x), Some(w), Some(mut y)) = (
            ins.first().and_then(|v| view_to_tensor(v, rows, ctx.row_offset)),
            ins.get(1).and_then(|v| view_to_tensor(v, None, 0)),
            outs.first().and_then(|v| view_to_tensor(v, rows, ctx.row_offset)),
        ) else {
            return PieStatus::Declined;
        };
        let plus_one = attrs.first().and_then(PieAttr::as_bool).unwrap_or(false);
        let eps = attrs.get(1).and_then(PieAttr::as_f32).unwrap_or(1e-6);
        let axis = attrs.get(2).and_then(|a| {
            if a.tag == pie_kernel_abi::PieAttrTag::Str as u32 && !a.str_ptr.is_null() {
                // SAFETY: `str_ptr` points to `str_len` UTF-8 bytes for the enqueue call.
                let bytes = unsafe {
                    core::slice::from_raw_parts(a.str_ptr.cast::<u8>(), a.str_len as usize)
                };
                core::str::from_utf8(bytes).ok()
            } else {
                None
            }
        });
        let axis_dim = attrs.get(3).and_then(PieAttr::as_u32);
        let res = match (axis, axis_dim, plus_one) {
            (Some("row") | None, _, false) => {
                kernels_cuda::elemwise::norm::rmsnorm(&kctx, x, w, eps, &mut y)
            }
            (Some("row") | None, _, true) => {
                kernels_cuda::elemwise::norm::rmsnorm_plus_one(&kctx, x, w, eps, &mut y)
            }
            (Some("per_head"), Some(hd), false) => {
                kernels_cuda::elemwise::norm::rmsnorm_per_head(&kctx, x, w, hd, eps, &mut y)
            }
            _ => return PieStatus::Declined,
        };
        match res {
            Ok(()) => PieStatus::Ok,
            Err(_) => PieStatus::Declined,
        }
    })
}

static NAME_RMSNORM: &[u8] = b"pie_kernels_cuda.rmsnorm\0";
pub static VTABLE_RMSNORM: PieKernelVtable = PieKernelVtable {
    abi_version: PIE_KERNEL_ABI_VERSION,
    struct_size: core::mem::size_of::<PieKernelVtable>() as u32,
    name: NAME_RMSNORM.as_ptr().cast::<c_char>(),
    plan: None,
    prepare: None,
    enqueue: enqueue_rmsnorm,
    destroy: None,
};

#[unsafe(no_mangle)]
pub extern "C" fn pie_kernel_rmsnorm() -> *const PieKernelVtable {
    &raw const VTABLE_RMSNORM
}

// ============================================================================
// 2. fused.residual_add
// ============================================================================

unsafe extern "C" fn enqueue_residual_add(raw: *const PieEnqueueCtx) -> i32 {
    ffi_guard!({
        // SAFETY: `raw` is the C-ABI enqueue context pointer passed by the engine.
        let Ok((ctx, kctx, ins, outs, _attrs)) = (unsafe { unpack_ctx(raw) }) else {
            return PieStatus::InvalidArg;
        };
        if ctx.live_rows == 0 {
            return PieStatus::Ok;
        }
        let rows = staged_rows(ctx);
        let (Some(x), Some(y), Some(mut y_out)) = (
            ins.first().and_then(|v| view_to_tensor(v, rows, ctx.row_offset)),
            ins.get(1).and_then(|v| view_to_tensor(v, rows, ctx.row_offset)),
            outs.first().and_then(|v| view_to_tensor(v, rows, ctx.row_offset)),
        ) else {
            return PieStatus::Declined;
        };
        if y.ptr != y_out.ptr {
            // Out-of-place residual add: let engine copy or handle via builtin.
            return PieStatus::Declined;
        }
        match kernels_cuda::elemwise::pointwise::residual_add(&kctx, x, &mut y_out) {
            Ok(()) => PieStatus::Ok,
            Err(_) => PieStatus::Declined,
        }
    })
}

static NAME_RESIDUAL_ADD: &[u8] = b"pie_kernels_cuda.residual_add\0";
pub static VTABLE_RESIDUAL_ADD: PieKernelVtable = PieKernelVtable {
    abi_version: PIE_KERNEL_ABI_VERSION,
    struct_size: core::mem::size_of::<PieKernelVtable>() as u32,
    name: NAME_RESIDUAL_ADD.as_ptr().cast::<c_char>(),
    plan: None,
    prepare: None,
    enqueue: enqueue_residual_add,
    destroy: None,
};

#[unsafe(no_mangle)]
pub extern "C" fn pie_kernel_residual_add() -> *const PieKernelVtable {
    &raw const VTABLE_RESIDUAL_ADD
}

// ============================================================================
// 3. fused.residual_add_rmsnorm
// ============================================================================

unsafe extern "C" fn enqueue_residual_add_rmsnorm(raw: *const PieEnqueueCtx) -> i32 {
    ffi_guard!({
        // SAFETY: `raw` is the C-ABI enqueue context pointer passed by the engine.
        let Ok((ctx, kctx, ins, outs, attrs)) = (unsafe { unpack_ctx(raw) }) else {
            return PieStatus::InvalidArg;
        };
        if ctx.live_rows == 0 {
            return PieStatus::Ok;
        }
        let rows = staged_rows(ctx);
        let (Some(x), Some(y), Some(w), Some(mut y_out), Some(mut out)) = (
            ins.first().and_then(|v| view_to_tensor(v, rows, ctx.row_offset)),
            ins.get(1).and_then(|v| view_to_tensor(v, rows, ctx.row_offset)),
            ins.get(2).and_then(|v| view_to_tensor(v, None, 0)),
            outs.first().and_then(|v| view_to_tensor(v, rows, ctx.row_offset)),
            outs.get(1).and_then(|v| view_to_tensor(v, rows, ctx.row_offset)),
        ) else {
            return PieStatus::Declined;
        };
        if y.ptr != y_out.ptr {
            return PieStatus::Declined;
        }
        let plus_one = attrs.first().and_then(PieAttr::as_bool).unwrap_or(false);
        let eps = attrs.get(1).and_then(PieAttr::as_f32).unwrap_or(1e-6);
        match kernels_cuda::elemwise::norm::residual_rmsnorm(
            &kctx, x, &mut y_out, w, plus_one, eps, &mut out,
        ) {
            Ok(true) => PieStatus::Ok,
            Ok(false) | Err(_) => PieStatus::Declined,
        }
    })
}

static NAME_RES_RMSNORM: &[u8] = b"pie_kernels_cuda.residual_add_rmsnorm\0";
pub static VTABLE_RES_RMSNORM: PieKernelVtable = PieKernelVtable {
    abi_version: PIE_KERNEL_ABI_VERSION,
    struct_size: core::mem::size_of::<PieKernelVtable>() as u32,
    name: NAME_RES_RMSNORM.as_ptr().cast::<c_char>(),
    plan: None,
    prepare: None,
    enqueue: enqueue_residual_add_rmsnorm,
    destroy: None,
};

#[unsafe(no_mangle)]
pub extern "C" fn pie_kernel_residual_add_rmsnorm() -> *const PieKernelVtable {
    &raw const VTABLE_RES_RMSNORM
}

// ============================================================================
// 4. fused.softcap
// ============================================================================

unsafe extern "C" fn enqueue_softcap(raw: *const PieEnqueueCtx) -> i32 {
    ffi_guard!({
        // SAFETY: `raw` is the C-ABI enqueue context pointer passed by the engine.
        let Ok((ctx, kctx, ins, outs, attrs)) = (unsafe { unpack_ctx(raw) }) else {
            return PieStatus::InvalidArg;
        };
        if ctx.live_rows == 0 {
            return PieStatus::Ok;
        }
        let rows = staged_rows(ctx);
        let (Some(x), Some(mut y)) = (
            ins.first().and_then(|v| view_to_tensor(v, rows, ctx.row_offset)),
            outs.first().and_then(|v| view_to_tensor(v, rows, ctx.row_offset)),
        ) else {
            return PieStatus::Declined;
        };
        if x.ptr != y.ptr {
            return PieStatus::Declined;
        }
        let Some(cap) = attrs.first().and_then(PieAttr::as_f32) else {
            return PieStatus::Declined;
        };
        match kernels_cuda::attn::merge::logit_softcap(&kctx, &mut y, cap) {
            Ok(()) => PieStatus::Ok,
            Err(_) => PieStatus::Declined,
        }
    })
}

static NAME_SOFTCAP: &[u8] = b"pie_kernels_cuda.softcap\0";
pub static VTABLE_SOFTCAP: PieKernelVtable = PieKernelVtable {
    abi_version: PIE_KERNEL_ABI_VERSION,
    struct_size: core::mem::size_of::<PieKernelVtable>() as u32,
    name: NAME_SOFTCAP.as_ptr().cast::<c_char>(),
    plan: None,
    prepare: None,
    enqueue: enqueue_softcap,
    destroy: None,
};

#[unsafe(no_mangle)]
pub extern "C" fn pie_kernel_softcap() -> *const PieKernelVtable {
    &raw const VTABLE_SOFTCAP
}

/// Static pack table for single-binary / `rlib` registration into
/// `pie_kernel_abi::loader::PluginRegistry`.
pub static PACK_ENTRIES: &[StaticPackEntry] = &[
    StaticPackEntry {
        symbol: "fused.rmsnorm",
        vtable: VTABLE_RMSNORM,
    },
    StaticPackEntry {
        symbol: "fused.residual_add",
        vtable: VTABLE_RESIDUAL_ADD,
    },
    StaticPackEntry {
        symbol: "fused.residual_add_rmsnorm",
        vtable: VTABLE_RES_RMSNORM,
    },
    StaticPackEntry {
        symbol: "fused.softcap",
        vtable: VTABLE_SOFTCAP,
    },
];

#[cfg(test)]
mod tests {
    use super::*;
    use pie_kernel_abi::loader::PluginRegistry;

    #[test]
    fn static_cuda_pack_registers_all_vtables_cleanly() {
        let mut reg = PluginRegistry::new();
        for &entry in PACK_ENTRIES {
            reg.register_static(entry).expect("valid vtable");
        }
        assert_eq!(reg.len(), PACK_ENTRIES.len());
        assert!(reg.get("fused.rmsnorm").is_some());
        assert!(reg.get("fused.residual_add").is_some());
        assert!(reg.get("fused.residual_add_rmsnorm").is_some());
        assert!(reg.get("fused.softcap").is_some());
    }
}
