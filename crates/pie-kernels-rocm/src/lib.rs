//! Consolidated ROCm kernel pack exposing [`PieKernelVtable`] C-ABI entries
//! (`cdylib` + static `rlib`, N6.2).

#![allow(unsafe_code)]

use core::ffi::c_char;

use dtype::Dtype;
use kernels_rocm::{Ctx, Tensor};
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
    } else {
        None
    }
}

unsafe fn slice_of<'a, T>(ptr: *const T, len: u32) -> &'a [T] {
    if ptr.is_null() || len == 0 {
        &[]
    } else {
        // SAFETY: caller guarantees `ptr` points to `len` initialized `T` values.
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
        Dtype::Bf16 | Dtype::F16 => 2,
        Dtype::F32 => 4,
        _ => 1,
    };
    let ptr = v.ptr.wrapping_add(u64::from(row_offset) * v.stride_rows * bpe);
    Some(Tensor::new(ptr, rows, v.cols, dt))
}

unsafe fn borrowed_ctx(handles: &PieBackendHandles) -> Option<Ctx> {
    if handles.backend_kind != PieBackendKind::Rocm as u32 || handles.stream.is_null() {
        return None;
    }
    // SAFETY: `handles.stream` is a live HIP stream borrowed for this enqueue call.
    Some(unsafe { Ctx::on(handles.stream) })
}

unsafe extern "C" fn enqueue_rmsnorm(raw: *const PieEnqueueCtx) -> i32 {
    ffi_guard!({
        if raw.is_null() {
            return PieStatus::InvalidArg;
        }
        // SAFETY: caller guarantees `raw` points to a valid `PieEnqueueCtx`.
        let ctx = unsafe { &*raw };
        if ctx.handles.is_null() {
            return PieStatus::InvalidArg;
        }
        // SAFETY: `ctx.handles` is non-null and points to valid backend handles.
        let Some(kctx) = (unsafe { borrowed_ctx(&*ctx.handles) }) else {
            return PieStatus::InvalidArg;
        };
        if ctx.live_rows == 0 {
            return PieStatus::Ok;
        }
        // SAFETY: `ctx.ins`/`outs`/`attrs` point to `n_*` elements for this call.
        let ins = unsafe { slice_of(ctx.ins, ctx.n_ins) };
        // SAFETY: `ctx.outs` points to `ctx.n_outs` valid tensor views.
        let outs = unsafe { slice_of(ctx.outs, ctx.n_outs) };
        // SAFETY: `ctx.attrs` points to `ctx.n_attrs` valid attributes.
        let attrs = unsafe { slice_of(ctx.attrs, ctx.n_attrs) };
        let rows = Some(ctx.live_rows);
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
                // SAFETY: `a.str_ptr` points to `a.str_len` UTF-8 bytes for this call.
                let bytes = unsafe {
                    core::slice::from_raw_parts(a.str_ptr.cast::<u8>(), a.str_len as usize)
                };
                core::str::from_utf8(bytes).ok()
            } else {
                None
            }
        });
        let res = match (axis, plus_one) {
            (Some("row") | None, false) => {
                kernels_rocm::elemwise::norm::rmsnorm(&kctx, x, w, eps, &mut y)
            }
            (Some("row") | None, true) => {
                kernels_rocm::elemwise::norm::rmsnorm_plus_one(&kctx, x, w, eps, &mut y)
            }
            _ => return PieStatus::Declined,
        };
        match res {
            Ok(()) => PieStatus::Ok,
            Err(_) => PieStatus::Declined,
        }
    })
}

static NAME_RMSNORM: &[u8] = b"pie_kernels_rocm.rmsnorm\0";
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
pub extern "C" fn pie_kernel_rocm_rmsnorm() -> *const PieKernelVtable {
    &raw const VTABLE_RMSNORM
}

pub static PACK_ENTRIES: &[StaticPackEntry] = &[StaticPackEntry {
    symbol: "fused.rmsnorm",
    vtable: VTABLE_RMSNORM,
}];

#[cfg(test)]
mod tests {
    use super::*;
    use pie_kernel_abi::loader::PluginRegistry;

    #[test]
    fn static_rocm_pack_registers_vtables_cleanly() {
        let mut reg = PluginRegistry::new();
        for &entry in PACK_ENTRIES {
            reg.register_static(entry).expect("valid vtable");
        }
        assert_eq!(reg.len(), PACK_ENTRIES.len());
    }
}
