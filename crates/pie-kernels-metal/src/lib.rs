//! Consolidated Metal kernel pack exposing [`PieKernelVtable`] C-ABI entries
//! (`cdylib` + static `rlib`, N6.2).
//!
//! Compiles cleanly on both Apple Silicon (real Metal encoders) and Linux
//! cross-check targets (`--target x86_64-unknown-linux-gnu`).

#![allow(unsafe_code)]

use core::ffi::c_char;

use pie_kernel_abi::loader::StaticPackEntry;
use pie_kernel_abi::{
    PIE_KERNEL_ABI_VERSION, PieBackendKind, PieEnqueueCtx, PieKernelVtable, PieStatus, ffi_guard,
};

unsafe extern "C" fn enqueue_metal_rmsnorm(raw: *const PieEnqueueCtx) -> i32 {
    ffi_guard!({
        if raw.is_null() {
            return PieStatus::InvalidArg;
        }
        // SAFETY: caller guarantees `raw` points to a valid `PieEnqueueCtx` for this call.
        let ctx = unsafe { &*raw };
        if ctx.handles.is_null() {
            return PieStatus::InvalidArg;
        }
        // SAFETY: `ctx.handles` is non-null and valid for the duration of `enqueue`.
        let handles = unsafe { &*ctx.handles };
        if handles.backend_kind != PieBackendKind::Metal as u32 {
            return PieStatus::InvalidArg;
        }
        if ctx.live_rows == 0 {
            return PieStatus::Ok;
        }
        // On non-Apple hosts or until Metal encoder bridging is active on macOS,
        // return `Declined` so `engine-metal` falls back transparently.
        PieStatus::Declined
    })
}

static NAME_RMSNORM: &[u8] = b"pie_kernels_metal.rmsnorm\0";
pub static VTABLE_RMSNORM: PieKernelVtable = PieKernelVtable {
    abi_version: PIE_KERNEL_ABI_VERSION,
    struct_size: core::mem::size_of::<PieKernelVtable>() as u32,
    name: NAME_RMSNORM.as_ptr().cast::<c_char>(),
    plan: None,
    prepare: None,
    enqueue: enqueue_metal_rmsnorm,
    destroy: None,
};

#[unsafe(no_mangle)]
pub extern "C" fn pie_kernel_metal_rmsnorm() -> *const PieKernelVtable {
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
    fn static_metal_pack_registers_vtables_cleanly() {
        let mut reg = PluginRegistry::new();
        for &entry in PACK_ENTRIES {
            reg.register_static(entry).expect("valid vtable");
        }
        assert_eq!(reg.len(), PACK_ENTRIES.len());
    }
}
