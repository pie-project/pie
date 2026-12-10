//! Host-only: the entries a `launch(native = ...)` pass names
//! (`poem_ir::LaunchPass::native`), kernels built outside the JIT whose
//! launch the host prepares, linked into the crate by `build.rs`. Each takes the pass's resolved arguments packed
//! as a kernel launch takes them, and launches on the stream.

#![allow(unsafe_code)]

use core::ffi::c_void;

/// One native entry: `params[i]` points at argument `i`; 0 is success, else
/// a CUDA runtime error code.
pub type Entry =
    unsafe extern "C" fn(params: *mut *mut c_void, count: u32, stream: *mut c_void) -> i32;

#[cfg(pie_fa3)]
unsafe extern "C" {
    fn pie_fa3_prefill_hd256(params: *mut *mut c_void, count: u32, stream: *mut c_void) -> i32;
}

/// Whether this build links FlashAttention-3's Hopper forward (`vendor/fa3`).
#[must_use]
pub const fn has_fa3() -> bool {
    cfg!(pie_fa3)
}

/// The entry `name` names, if this build links it.
#[must_use]
pub fn entry(name: &str) -> Option<Entry> {
    match name {
        #[cfg(pie_fa3)]
        "fa3_prefill_hd256" => Some(pie_fa3_prefill_hd256),
        _ => None,
    }
}
