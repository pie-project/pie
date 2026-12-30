#[cfg(feature = "backend-cuda")]
extern crate backend_cuda as _;

/// Guest regions compiled in processes of their own: a host program of ROCm
/// answers [`region_compiler::main_if_asked`] first in its `main` and calls
/// [`region_compiler::register`].
#[cfg(feature = "rocm")]
pub use backend_cuda::program::helper as region_compiler;

/// mimalloc returning to the system the pages its freed blocks still hold,
/// and holding none from here on ([`hold_no_freed_heap`]): it purges them
/// only from later allocator calls, so the planes a load lands stay
/// committed through the reservations made right after
/// ([`engine::memory::return_freed_heap`]).
#[cfg(feature = "net")]
#[allow(unsafe_code)]
fn return_freed_heap() {
    hold_no_freed_heap();
    // SAFETY: `mi_collect` takes no pointers; with `force` it purges this
    // thread's heap and the segments other threads abandoned.
    unsafe { libmimalloc_sys::mi_collect(true) }
}

/// mimalloc holding no page its blocks have left: a page is committed as
/// it is first written and given back as soon as its last block is freed.
/// Its defaults commit a page whole when it is made and keep a freed page a
/// second for reuse, purged only from its own thread's later calls, so the
/// pages of the threads that go quiet after a load (its compile and warm-up
/// workers) stay committed through serving, where the process's footprint
/// is what the device has left beside it. On Inkling-2-Mini that held
/// 750 MiB of heap at ready over 285 MiB of live blocks; with these the heap
/// is 285 MiB, and decode and prefill run as fast.
///
/// They are held off while the weights land and set once they have: a
/// landing allocates and frees each blob's buffers in turn, and with these
/// set every buffer's pages are given back as it is freed and faulted in
/// anew for the next. On P-Image-OSS at u4g64 that was 23 M page faults
/// and 88 to 99 s of system time a landing; held off, 6 M and 52 to 58 s,
/// and the heap at ready no larger. A landing holds at most its largest
/// blob's pages past what it would hold with them set. The first
/// landing to end sets them for the process: a second engine of the same
/// server lands with them set. A Mac's lands with them set too: held off,
/// 100 to 200 MiB stayed at ready (Qwen3 4B on an M5), which returning the
/// heap at the landing's end did not give back, for a tenth of a second.
#[cfg(feature = "net")]
#[allow(unsafe_code)]
fn hold_no_freed_heap() {
    // SAFETY: `mi_option_set` takes no pointers.
    unsafe {
        libmimalloc_sys::mi_option_set(MI_OPTION_PURGE_DELAY, 0);
        libmimalloc_sys::mi_option_set(MI_OPTION_PAGE_COMMIT_ON_DEMAND, 1);
    }
}

/// `mimalloc.h`'s `mi_option_e` (v3) entries libmimalloc-sys names none of.
#[cfg(feature = "net")]
const MI_OPTION_PURGE_DELAY: libmimalloc_sys::mi_option_t = 15;
#[cfg(feature = "net")]
const MI_OPTION_PAGE_COMMIT_ON_DEMAND: libmimalloc_sys::mi_option_t = 40;

#[cfg(all(test, feature = "net"))]
mod allocator_tests {
    /// The options are the ones `mimalloc.h` numbers so: the enum ends where
    /// libmimalloc-sys says, and each reads back as set.
    #[test]
    #[allow(unsafe_code)]
    fn the_freed_heap_options_are_mimallocs() {
        assert_eq!(libmimalloc_sys::_mi_option_last, 47);
        super::hold_no_freed_heap();
        // SAFETY: `mi_option_get` takes no pointers.
        unsafe {
            assert_eq!(
                libmimalloc_sys::mi_option_get(super::MI_OPTION_PURGE_DELAY),
                0
            );
            assert_eq!(
                libmimalloc_sys::mi_option_get(super::MI_OPTION_PAGE_COMMIT_ON_DEMAND),
                1
            );
        }
    }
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
pub use engine::device_ended;
pub use engine::starting::EMBEDDED_LOG;
pub use shard::group::DRAIN_GRACE;
#[cfg(not(target_arch = "wasm32"))]
pub use shard::group::{FatalFaultGuard, on_fatal_shard_fault};
#[cfg(not(target_arch = "wasm32"))]
pub use shard::remote::say_goodbye;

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
