//! What this worker tells the cluster's directory it holds.

use std::collections::HashSet;

use crate::store::kv::hash::Hash256;
use crate::store::registry::with_kv_lock;

/// The nodes or cache entries a report reads under the lock every guest's
/// fire waits on before it lets go: a full cache read in one go held it tens
/// of ms each second.
const REPORT_SLICE: usize = 1024;

/// Every sealed page this worker holds, by key: what it reports to the
/// directory.
pub fn sealed_keys() -> HashSet<Hash256> {
    let mut keys = HashSet::new();
    for stores in crate::store::registry::all_for_model(0) {
        // copied under the lock every guest's fire waits on, hashed after
        let nodes = with_kv_lock(&stores.kv, "offload-report", |kv| kv.node_ids());
        for slice in nodes.chunks(REPORT_SLICE) {
            keys.extend(with_kv_lock(&stores.kv, "offload-report", |kv| {
                kv.sealed_key_list(slice)
            }));
        }
    }
    keys
}

/// The sealed pages this worker holds off the device, by key: `false` on
/// the host, `true` on disk. A page on two tiers is where it can be read.
pub fn off_device_keys() -> std::collections::HashMap<Hash256, bool> {
    let mut keys = std::collections::HashMap::new();
    for stores in crate::store::registry::all_for_model(0) {
        let nodes = with_kv_lock(&stores.kv, "offload-report", |kv| kv.node_ids());
        for slice in nodes.chunks(REPORT_SLICE) {
            keys.extend(with_kv_lock(&stores.kv, "offload-report", |kv| {
                kv.off_device_key_list(slice)
            }));
        }
    }
    keys
}

/// Every cache entry this worker holds, as its pages' keys from token 0.
pub fn cached_runs() -> Vec<Vec<Hash256>> {
    let mut runs = Vec::new();
    for stores in crate::store::registry::all_for_model(0) {
        let entries = with_kv_lock(&stores.kv, "offload-report", |kv| kv.cache_ids());
        for slice in entries.chunks(REPORT_SLICE) {
            runs.extend(with_kv_lock(&stores.kv, "offload-report", |kv| {
                kv.cached_runs_of(slice)
            }));
        }
    }
    runs
}

/// The tokens one kv page holds; none without a model.
pub fn page_tokens() -> Option<u32> {
    let stores = crate::store::registry::all_for_model(0);
    stores.first().map(|stores| stores.kv_page_size)
}
