//! Other workers' part in this one's passes: a pass's prefill run on a peer
//! (`prefill`, streamed as it is computed by `stream`), and pages another
//! worker's cache holds (`directory`).

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{LazyLock, RwLock};

pub mod directory;
pub mod executors;
pub mod prefill;
pub mod stream;

/// `usize::MAX`: unset, so no pass is worth sending.
static PREFILL_MIN_SUFFIX_TOKENS: AtomicUsize = AtomicUsize::new(usize::MAX);

static HOME_KV_HANDLE: LazyLock<RwLock<Option<engine::KvHandle>>> =
    LazyLock::new(|| RwLock::new(None));

/// Optional TCP `pie-pool` address for direct `Shard -> Pool -> Shard` P/D KV transfer.
static POOL_ADDR: LazyLock<RwLock<Option<String>>> = LazyLock::new(|| RwLock::new(None));

/// Total KV bytes proxied through the Runtime process (must remain `0` on the
/// direct `Shard -> Pool -> Shard` data plane).
static RUNTIME_KV_BYTES_PROXIED: AtomicU64 = AtomicU64::new(0);

/// Total KV bytes transferred directly on the `Shard -> Pool -> Shard`
/// data plane without traversing the Runtime process.
static SHARD_DATA_PLANE_KV_BYTES: AtomicU64 = AtomicU64::new(0);

/// Configures the TCP `pie-pool` endpoint for direct `Shard -> Pool -> Shard` P/D.
pub fn set_pool_addr(addr: Option<String>) {
    *POOL_ADDR.write().unwrap() = addr;
}

/// Returns the configured TCP `pie-pool` endpoint, if any.
#[must_use]
pub fn pool_addr() -> Option<String> {
    POOL_ADDR.read().unwrap().clone()
}

/// Records `bytes` of KV data that traversed the Runtime process proxy path.
pub fn record_runtime_kv_proxied(bytes: u64) {
    RUNTIME_KV_BYTES_PROXIED.fetch_add(bytes, Ordering::Relaxed);
}

/// Records `bytes` of KV data transferred directly on the shard data plane.
pub fn record_shard_data_plane_kv(bytes: u64) {
    SHARD_DATA_PLANE_KV_BYTES.fetch_add(bytes, Ordering::Relaxed);
}

/// Returns total KV bytes proxied through the Runtime process.
#[must_use]
pub fn runtime_kv_bytes_proxied() -> u64 {
    RUNTIME_KV_BYTES_PROXIED.load(Ordering::Relaxed)
}

/// Returns total KV bytes transferred directly on the shard data plane.
#[must_use]
pub fn shard_data_plane_kv_bytes() -> u64 {
    SHARD_DATA_PLANE_KV_BYTES.load(Ordering::Relaxed)
}

/// The configuration's shortest suffix worth a helper's prefill. Unset,
/// this worker's passes stay home; and so do those of a model whose
/// sequences keep more than their pages, which is said once.
pub fn configure(prefill_min_suffix_tokens: Option<usize>) {
    let keeps = crate::model::registered().is_some_and(|model| model.rs_caps().has_state());
    if prefill_min_suffix_tokens.is_some() && keeps {
        tracing::warn!(
            "`[offload] prefill_min_suffix_tokens` sends no pass away here: this model keeps a \
             recurrent state or a window beside its kv pages, which no helper hands over, so \
             every prompt is computed on this worker"
        );
    }
    PREFILL_MIN_SUFFIX_TOKENS.store(
        prefill_min_suffix_tokens.unwrap_or(usize::MAX),
        Ordering::Release,
    );
}

/// This worker's kv as its engine exported it, for peers to read in place.
pub fn set_home_kv_handle(handle: engine::KvHandle) {
    *HOME_KV_HANDLE.write().unwrap() = Some(handle);
}

pub fn home_kv_handle() -> Option<engine::KvHandle> {
    HOME_KV_HANDLE.read().unwrap().clone()
}

/// Below this many uncached tokens a pass is not worth sending away.
/// Starts, once, the sweep that gives back what askers left past their
/// TTLs, pages held for one that never released them and runs no fetch
/// took, so an executor that serves nothing more still lets them go.
fn sweep_idle() {
    if SWEEPING.swap(true, Ordering::AcqRel) {
        return;
    }
    let every = prefill::LEASE_TTL.min(stream::UNTAKEN_TTL) / 2;
    crate::rt::spawn(async move {
        let mut tick = crate::rt::time::interval(every);
        loop {
            tick.tick().await;
            prefill::expire_leases();
            stream::expire_untaken();
        }
    });
}

/// The sweep ends with its runtime; the next boot's starts its own.
static SWEEPING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Forgets the boot's offload state, for [`crate::bootstrap::reset`]. What
/// the cluster link set (directory, remote, dialer, peer) is the link's,
/// which outlives a boot.
pub(crate) fn reset() {
    PREFILL_MIN_SUFFIX_TOKENS.store(usize::MAX, Ordering::Release);
    *HOME_KV_HANDLE.write().unwrap() = None;
    *POOL_ADDR.write().unwrap() = None;
    RUNTIME_KV_BYTES_PROXIED.store(0, Ordering::Relaxed);
    SHARD_DATA_PLANE_KV_BYTES.store(0, Ordering::Relaxed);
    SWEEPING.store(false, Ordering::Release);
    prefill::reset();
    directory::reset();
    executors::reset();
    stream::reset();
}

pub(crate) fn prefill_min_suffix_tokens() -> Option<usize> {
    match PREFILL_MIN_SUFFIX_TOKENS.load(Ordering::Acquire) {
        usize::MAX => None,
        n => Some(n),
    }
}
