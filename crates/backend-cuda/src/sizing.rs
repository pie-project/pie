//! The size-only walk (`crate::kernels_cuda::sizing`): a load walks the
//! compositions it is about to arm with launches, copies and commits
//! standing still, and holds for arming what that walk says arming will
//! take. The device layer's commits and spans answer it here.

pub use crate::kernels_cuda::sizing::{Footprint, active, begin, end, stands_in};
// The fire row counts a walk asks the cuBLASLt legs at: ROCm's walk scans
// no row counts, so states none.
#[cfg(not(feature = "rocm"))]
pub use crate::kernels_cuda::sizing::fire_rows;

/// The base an unbacked span is named by in a walk: never dereferenced.
pub const STAND_IN: u64 = crate::kernels_cuda::sizing::STAND_IN as u64;

/// The scratch `launch` takes, sized by a walk of it and laid in a zeroed
/// buffer: what a launch run outside a load (a test, a bench) takes its
/// slabs from. The slabs lie in the buffer returned, which the caller holds
/// past every launch that takes them; `None` where it takes none.
#[allow(unsafe_code)]
pub fn laid(launch: impl FnOnce()) -> crate::error::Result<Option<crate::device::Buffer>> {
    begin();
    launch();
    let placed = end().placed();
    if placed.is_empty() {
        return Ok(None);
    }
    let buffer =
        crate::device::Buffer::zeroed(crate::kernels_cuda::jit::Slabs::placed_bytes(&placed))?;
    // SAFETY: `buffer` is zeroed device memory of the bytes these slabs
    // take, handed to the caller to hold past the launches that take them.
    unsafe {
        crate::kernels_cuda::jit::Slabs::place(buffer.ptr() as *mut std::ffi::c_void, &placed);
    }
    Ok(Some(buffer))
}
