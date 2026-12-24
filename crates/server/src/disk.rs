use std::path::{Path, PathBuf};

/// Where a load's KV slot files live when `[engine.memory] disk_path` names no
/// explicit path.
///
/// They never outlive the process, so no run can read another's KV: the
/// directory is named by the checkpoint's path, and no byte of the
/// checkpoint is read for it.
pub fn kv_dir(cache_dir: &Path, model_path: &Path) -> PathBuf {
    let path = std::fs::canonicalize(model_path).unwrap_or_else(|_| model_path.into());
    let named = blake3::hash(path.as_os_str().as_encoded_bytes());
    cache_dir
        .join("kv")
        .join(format!("scratch-{}", named.to_hex()))
}
