//! Other workers' part in this one's passes: a pass's prefill run on a
//! helper (`prefill`), its pages carried by the cluster's pool, and what the
//! cluster is told this worker holds (`directory`).

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{LazyLock, RwLock};

pub mod directory;
pub mod executors;
pub mod prefill;

/// `usize::MAX`: unset, so no pass is worth sending.
static PREFILL_MIN_SUFFIX_TOKENS: AtomicUsize = AtomicUsize::new(usize::MAX);

/// Whether the log said that no pool carries the passes sent away.
static NO_POOL_SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Optional TCP `pie-pool` address for direct `Shard -> Pool -> Shard` P/D KV transfer.
static POOL_ADDR: LazyLock<RwLock<Option<String>>> = LazyLock::new(|| RwLock::new(None));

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

/// Records `bytes` of KV data transferred directly on the shard data plane.
pub fn record_shard_data_plane_kv(bytes: u64) {
    SHARD_DATA_PLANE_KV_BYTES.fetch_add(bytes, Ordering::Relaxed);
}

/// Returns total KV bytes transferred directly on the shard data plane.
#[must_use]
pub fn shard_data_plane_kv_bytes() -> u64 {
    SHARD_DATA_PLANE_KV_BYTES.load(Ordering::Relaxed)
}

/// The pool that carries a helper's pages here. `None` while the cluster has
/// none, said once: a pool that joins later is used from then on.
pub(crate) fn pool_to_carry() -> Option<String> {
    let pool = pool_addr();
    if pool.is_none() && !NO_POOL_SAID.swap(true, Ordering::Relaxed) {
        tracing::warn!(
            "`[offload] prefill_min_suffix_tokens` sends passes to other workers through a pool, \
             and this cluster has none: every pass runs on this worker until a `pie-pool` joins"
        );
    }
    pool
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

/// Forgets the boot's offload state, for [`crate::bootstrap::reset`]. What
/// the cluster link set (the dialer) is the link's,
/// which outlives a boot.
pub(crate) fn reset() {
    PREFILL_MIN_SUFFIX_TOKENS.store(usize::MAX, Ordering::Release);
    NO_POOL_SAID.store(false, Ordering::Relaxed);
    *POOL_ADDR.write().unwrap() = None;
    SHARD_DATA_PLANE_KV_BYTES.store(0, Ordering::Relaxed);
    executors::reset();
}

pub(crate) fn prefill_min_suffix_tokens() -> Option<usize> {
    match PREFILL_MIN_SUFFIX_TOKENS.load(Ordering::Acquire) {
        usize::MAX => None,
        n => Some(n),
    }
}
