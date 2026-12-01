pub mod api;
pub mod boot;
#[cfg(not(target_arch = "wasm32"))]
pub mod check;
pub mod chip;
pub mod device;
pub mod encode;
pub mod guest;
mod landing;
pub mod program;
pub mod rates;
pub mod serve;
pub mod tuning;

pub use boot::open;
#[cfg(feature = "wgpu")]
pub use boot::{open_with_device, request_device};

/// The built-in kernel specs this backend implements (`kernels/gpu/optim.star`).
#[must_use]
pub fn specs() -> &'static [poem_ir::KernelSpec] {
    poem_compiler::kernels::builtin_specs("wgpu")
}

/// The compiled kernel catalog for wgpu (built-ins + native `$PIE_HOME/kernels/` overlay;
/// zero Starlark runtime on `wasm32`).
#[must_use]
pub fn catalog() -> poem_compiler::fuse::select::CompiledCatalog {
    poem_compiler::kernels::load_catalog("wgpu")
}
