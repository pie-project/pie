#[cfg(feature = "backend-cuda")]
extern crate backend_cuda as _;

/// Guest regions compiled in processes of their own: a host program of ROCm
/// answers [`region_compiler::main_if_asked`] first in its `main` and calls
/// [`region_compiler::register`].
#[cfg(feature = "rocm")]
pub use backend_cuda::program::helper as region_compiler;

/// mimalloc returning to the system the pages its freed blocks still hold:
/// it purges them only from later allocator calls, so the planes a load
/// lands stay committed through the reservations made right after
/// ([`engine::memory::return_freed_heap`]).
#[cfg(feature = "net")]
#[allow(unsafe_code)]
fn return_freed_heap() {
    // SAFETY: `mi_collect` takes no pointers; with `force` it purges this
    // thread's heap and the segments other threads abandoned.
    unsafe { libmimalloc_sys::mi_collect(true) }
}

pub mod backend;
pub mod boot;
#[cfg(feature = "net")]
pub mod cli;
pub mod config;
pub mod disk;
pub mod embed;
#[cfg(feature = "net")]
pub mod rendezvous;
#[cfg(feature = "net")]
pub mod serve;
pub mod topology;
pub mod tp_gate;
pub mod translate;
pub mod weights;

#[cfg(not(target_arch = "wasm32"))]
pub use shard::group::{DRAIN_GRACE, FatalFaultGuard, on_fatal_shard_fault};

#[cfg(feature = "net")]
pub mod http;
#[cfg(feature = "net")]
mod link;

pub use config::Config;
pub use fabric::control::Role;
#[cfg(feature = "net")]
pub use link::reshard;
#[cfg(feature = "net")]
pub use serve::{WorkerHandle, run, run_mesh};

/// Swaps the worker policy for the one `config`'s `[runtime] worker_policy` names
/// (a SIGHUP's reload): it loads whole or the running one goes on
/// ([`runtime::policy::reload`]).
#[cfg(not(target_arch = "wasm32"))]
pub async fn reload_policy(config: &Config) -> anyhow::Result<()> {
    let name = config.runtime.worker_policy.clone();
    let component = daemon::paths::policy_component(&name)?;
    tokio::task::spawn_blocking(move || runtime::policy::reload(&name, &component))
        .await?
        .map_err(|why| anyhow::anyhow!("reload the worker policy: {why}"))
}

/// Where an embedding package ships `share/pie`, stated before its first boot,
/// and where it is looked for.
#[cfg(not(target_arch = "wasm32"))]
pub use daemon::paths::{set_share_dir, share_dirs};
#[cfg(not(target_arch = "wasm32"))]
pub use embed::Server;
pub use embed::{
    ByteSize, Embedded, Engine, EngineKind, Loaded, Runahead, Settings, Summary, recv_frames,
    send_frame, sys,
};
