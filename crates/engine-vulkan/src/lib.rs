pub mod api;
pub mod boot;
pub mod check;
pub mod chip;
pub mod comm;
pub mod device;
pub mod encode;
pub mod guest;
pub mod program;
pub mod rates;
pub(crate) mod record;
pub mod serve;
pub mod tune;
pub mod tuning;

pub use boot::open;

/// The built-in kernel specs this backend implements (`kernels/gpu/optim.star`).
#[must_use]
pub fn specs() -> &'static [poem_ir::KernelSpec] {
    poem_compiler::kernels::builtin_specs("vulkan")
}

/// The compiled kernel catalog for Vulkan (built-ins + `$PIE_HOME/kernels/` overlay).
#[must_use]
pub fn catalog() -> poem_compiler::fuse::select::CompiledCatalog {
    poem_compiler::kernels::load_catalog("vulkan")
}
