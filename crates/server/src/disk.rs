use std::path::{Path, PathBuf};

/// Where a load's KV slot files live when `[engine.memory] disk_path` names no
/// explicit path.
///
/// A persistent tier holds KV computed from these exact weights and is read
/// again by the next run: one directory per checkpoint content digest, so
/// no run reads KV another checkpoint wrote. The digest reads each file once
/// and is memoized beside the directories by each file's stats
/// ([`crate::weights::model_artifact_digest`]).
///
/// A scratch tier (the default) never outlives its process, so no run can
/// read another's KV: its directory is named by the checkpoint's path, and
/// no byte of the checkpoint is read for it.
pub fn kv_dir(cache_dir: &Path, model_path: &Path, persistent: bool) -> anyhow::Result<PathBuf> {
    let kv = cache_dir.join("kv");
    if !persistent {
        let path = std::fs::canonicalize(model_path).unwrap_or_else(|_| model_path.into());
        let named = blake3::hash(path.as_os_str().as_encoded_bytes());
        return Ok(kv.join(format!("scratch-{}", named.to_hex())));
    }
    let digest = crate::weights::model_artifact_digest(model_path, &kv.join("digests"))?;
    Ok(kv.join(blake3::Hash::from(digest).to_hex().as_str()))
}
