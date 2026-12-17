//! The tests that run the ranks of one group in one process: a binary of
//! their own. Rank `r` runs on device `r % count` (`PIE_EP_RANKS` ranks,
//! two by default), so a pair runs on two peers and a larger group puts
//! several ranks on a device. A rank spins in a barrier until its peers
//! arrive, and a legacy-stream call from a test running beside it (in this
//! process, on its device) waits on that spin while holding back a peer's
//! launch: the group's ranks and nothing else, one test at a time.
#![cfg(any(feature = "cuda", feature = "rocm"))]

// Every work queue a context may have, before CUDA's first call reads the
// count and before any thread runs: a group of four or eight ranks on one
// device needs more than the default eight (`ep::wire` refuses it).
#[cfg(target_os = "linux")]
#[used]
#[allow(unsafe_code)]
#[unsafe(link_section = ".init_array")]
static WORK_QUEUES: extern "C" fn() = {
    extern "C" fn queues() {
        // HIP's hardware queues a device's streams round-robin over
        // (`GPU_MAX_HW_QUEUES`, four by default) are CUDA's work queues here.
        let var = if cfg!(feature = "rocm") {
            "GPU_MAX_HW_QUEUES"
        } else {
            "CUDA_DEVICE_MAX_CONNECTIONS"
        };
        if std::env::var_os(var).is_none() {
            // SAFETY: a constructor, before main and before any thread.
            unsafe { std::env::set_var(var, "32") };
        }
    }
    queues
};

/// Held by each test for its whole run. A test that fails leaves nothing
/// behind it guards, so the next still runs.
#[allow(
    clippy::disallowed_methods,
    reason = "the lock guards no state, so a test that panicked holding it left none half-written"
)]
pub fn alone() -> std::sync::MutexGuard<'static, ()> {
    static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    ONE.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

mod an_expert_parallel_pair_answers_what_one_rank_answers;
mod an_expert_parallel_wire_carries_tokens_out_and_back;
#[path = "../backend_cuda/common/require_device.rs"]
mod common;
mod micro;
#[path = "../../../backend-gpu/suite/norm_plane.rs"]
mod norm_plane;
mod peer_collectives_answer_what_every_rank_holds;
