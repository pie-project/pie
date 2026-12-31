//! What backend-vulkan and backend-wgpu share. Everything here is generic
//! over a [`GpuApi`]: the API half (buffers, frames, kernel encoding) stays
//! in each backend crate, which instantiates these types with its own.

/// The clock this crate reads: std's, or on wasm32, where std's panics, the
/// page's (`web_std`), as backend-wgpu's and the runtime's are.
#[cfg(not(target_arch = "wasm32"))]
pub type Instant = std::time::Instant;
#[cfg(target_arch = "wasm32")]
pub type Instant = web_std::time::Instant;

pub mod adapter;
pub mod api;
pub mod arena;
pub mod backend;
pub mod beam;
pub mod books;
#[cfg(not(target_arch = "wasm32"))]
pub mod check;
pub mod chunks;
pub mod clock;
pub mod decoded;
pub mod dense;
mod dispatch;
pub mod ended;
pub mod error;
pub mod experts;
pub mod floor;
pub mod guest;
pub mod handles;
pub mod host_memory;
pub mod inputs;
pub mod kernel_profile;
#[path = "kernels_slang/lib.rs"]
pub mod kernels_slang;
pub mod layout_abi;
pub mod mask;
pub mod matrices;
pub mod named;
pub mod naming;
pub mod plugins;
#[cfg(not(target_arch = "wasm32"))]
pub mod pread;
pub mod probe;
pub mod program;
pub mod rates;
pub mod ring;
pub mod rs;
pub mod run;
pub mod scratch;
pub mod serve;
pub mod settle;
pub mod store;
pub mod stored;
pub mod submit;
pub mod top;
pub mod tuning;
pub mod weight_store;
pub mod weights;
pub mod window;

pub use backend::{Buffer, GpuApi, Memory};
pub use books::{Books, Owner};
pub use error::{Fault, Result, kernel, storage_buffers, workgroup_memory, workgroups};
pub use handles::{Binding, Handles, NIL, view_start};
pub use settle::{Airborne, Arms, Done};

/// In the tab, a turn given up while a wait's condition does not hold: the
/// green thread waiting yields to the page's other tasks (one of which makes
/// it hold) and is polled again, where natively the waiter blocks on its
/// Condvar. Off a green thread there is no turn to give: refused by name
/// rather than spun on the page's only thread.
#[cfg(target_arch = "wasm32")]
pub(crate) fn yield_turn(what: &'static str) {
    assert!(
        web_std::thread::in_green_thread(),
        "{what} would wait on the tab's only thread off a green thread"
    );
    web_std::thread::yield_now();
}
