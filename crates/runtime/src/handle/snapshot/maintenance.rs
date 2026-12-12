//! Disk-only access to names, shared by the running server and offline commands.
use super::*;
use anyhow::Context;

/// Workers hold shared locks for their boots; offline operations need it exclusively.
pub(super) fn lock(root: &Path, shared: bool) -> anyhow::Result<std::fs::File> {
    std::fs::create_dir_all(root)?;
    let file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(root.join(".store.lock"))?;
    let context = || format!("could not lock snapshot store {}", root.display());
    if shared {
        file.lock_shared().with_context(context)?;
    } else {
        file.try_lock().with_context(context)?;
    }
    Ok(file)
}

pub(super) fn read_manifest(dir: &Path) -> std::io::Result<Manifest> {
    let bytes = std::fs::read(dir.join(MANIFEST))?;
    serde_json::from_slice(&bytes)
        .or_else(|error| {
            // Older local saves can be listed and removed even if they cannot be loaded.
            let mut value: Value = serde_json::from_slice(&bytes)?;
            if value.get("shards").is_none()
                && value
                    .as_object_mut()
                    .and_then(|object| object.remove("state_hash"))
                    .is_some()
            {
                serde_json::from_value(value)
            } else {
                Err(error)
            }
        })
        .map_err(std::io::Error::other)
}

/// Gives back a name; what its pages share with others stays.
pub(super) fn delete(root: &Path, dir: &Path, manifest: Option<&Manifest>) -> std::io::Result<()> {
    let gone = root.join(format!("tmp-{}", Uuid::new_v4()));
    std::fs::rename(dir, &gone)?;
    std::fs::remove_dir_all(&gone)?;
    if let Some(manifest) = manifest {
        unlink_unread(&root.join(SHARED).join(&manifest.domain), &manifest.files)?;
    }
    Ok(())
}

pub(super) fn retire_sharded(
    root: &Path,
    dir: &Path,
    manifest: &Manifest,
    shares: &SavedShards,
) -> std::io::Result<PathBuf> {
    Uuid::parse_str(&shares.id).map_err(std::io::Error::other)?;
    let owed = root.join(format!("{OWED}{}", shares.id));
    record_owed(&owed)?;
    delete(root, dir, Some(manifest))?;
    sync_dir(root)?;
    Ok(owed)
}

pub(super) fn retire(root: &Path, dir: &Path) -> std::io::Result<Option<(String, PathBuf)>> {
    let manifest = read_manifest(dir).ok();
    if let Some(manifest) = &manifest
        && let Some(shares) = &manifest.shards
    {
        let owed = retire_sharded(root, dir, manifest, shares)?;
        return Ok(Some((shares.id.clone(), owed)));
    }
    delete(root, dir, manifest.as_ref())?;
    Ok(None)
}

pub(super) fn list(root: &Path, prefix: &str) -> std::io::Result<Vec<Value>> {
    let mut out = Vec::new();
    let entries = match std::fs::read_dir(root) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(out),
        other => other?,
    };
    for entry in entries {
        let entry = entry?;
        let file = entry.file_name();
        let Some(name) = file
            .to_str()
            .and_then(|name| name.strip_prefix('s'))
            .and_then(unhex)
            .and_then(|name| String::from_utf8(name).ok())
        else {
            continue;
        };
        if !name.starts_with(prefix) {
            continue;
        }
        let Ok(manifest) = read_manifest(&entry.path()) else {
            continue;
        };
        out.push(json!({
            "name": name,
            "tokens": manifest.tokens,
            "bytes": manifest.bytes,
            "last_used": last_used(&entry.path().join(MANIFEST)),
        }));
    }
    out.sort_by_key(|snapshot| snapshot["name"].to_string());
    Ok(out)
}

/// List published saved names in a tenant, without a running model.
pub fn list_saved(root: &Path, tenant: &str, prefix: &str) -> anyhow::Result<Value> {
    let _lock = lock(root, false)?;
    let snapshots = list(&tenant_dir(root, tenant), prefix)?;
    Ok(json!({ "snapshots": snapshots }))
}

/// Delete a single published name, without a running model.
pub fn delete_saved(root: &Path, tenant: &str, name: &str) -> anyhow::Result<()> {
    let _lock = lock(root, false)?;
    let dir = dir_of(root, tenant, name)?;
    if !dir.exists() {
        return Err(no_snapshot(name).into());
    }
    let manifest = read_manifest(&dir)?;
    anyhow::ensure!(
        manifest.shards.is_none(),
        "delete a sharded snapshot through its running server"
    );
    delete(&tenant_dir(root, tenant), &dir, Some(&manifest))?;
    Ok(())
}
