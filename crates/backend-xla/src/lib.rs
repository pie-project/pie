pub mod adapter;
pub mod api;
pub mod beam;
pub mod bench;
pub mod boot;
pub mod chip;
pub mod chunks;
pub mod device;
mod dispatch;
pub mod dit;
pub mod emit;
mod error;
pub mod exec;
pub mod guest;
pub mod handle;
pub mod inputs;
pub mod lower;
pub mod mask;
pub mod pack;
pub mod pjrt;
pub mod program;
pub mod readout;
pub mod rows;
pub mod rs;
pub mod run;
pub mod serve;
pub mod settle;
pub mod snapshot;
pub mod store;
pub mod stored;
pub mod trace;
pub mod weights;
pub mod window;

pub use api::{ContractFor, DeviceBoot, Xla};
pub use boot::open;
pub use error::{Fault, Result, kernel};
pub use serve::{Boot, Fired, Lane, Media, Seated, Shell};

/// The built-in kernel specs this backend implements (`kernels/xla/optim.star`).
#[must_use]
pub fn specs() -> &'static [poem_ir::KernelSpec] {
    poem_compiler::kernels::builtin_specs("xla")
}

/// The compiled kernel catalog for XLA (built-ins + `$PIE_HOME/kernels/` overlay).
#[must_use]
pub fn catalog() -> poem_compiler::fuse::select::CompiledCatalog {
    poem_compiler::kernels::load_catalog("xla")
}
