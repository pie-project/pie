//! Disk-only access to names, shared by the running server and offline commands.
use super::*;
use anyhow::Context;

/// Workers hold shared locks for their boots; offline operations need it exclusively.
pub(super) fn lock(root: &Path, shared: bool) -> anyhow::Result<std::fs::File> {
    shard::lock_store(root, shared)
        .with_context(|| format!("could not lock snapshot store {}", root.display()))
}

pub(super) fn read_manifest(dir: &Path) -> std::io::Result<Manifest> {
    let bytes = std::fs::read(dir.join(MANIFEST))?;
    serde_json::from_slice(&bytes)
        .or_else(|error| {
            // Older local saves also recorded a recurrent-state hash. They can be
            // listed and removed without making their old layout loadable.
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
pub(super) fn delete(
    root: &Path,
    dir: &Path,
    manifest: Option<&Manifest>,
) -> std::io::Result<Option<(String, PathBuf)>> {
    let owed = if let Some(shares) = manifest.and_then(|m| m.shards.as_ref()) {
        // The id must be safe to use as the owed record’s filename.
        Uuid::parse_str(&shares.id).map_err(std::io::Error::other)?;
        let owed = root.join(format!("{OWED}{}", shares.id));
        record_owed(&owed)?;
        Some((shares.id.clone(), owed))
    } else {
        None
    };
    let gone = root.join(format!("tmp-{}", Uuid::new_v4()));
    std::fs::rename(dir, &gone)?;
    std::fs::remove_dir_all(&gone)?;
    if owed.is_some() {
        sync_dir(root)?;
    }
    if let Some(manifest) = manifest {
        unlink_unread(&root.join(SHARED).join(&manifest.domain), &manifest.files)?;
    }
    Ok(owed)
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
    let tenant = tenant_dir(root, tenant);
    if let Some(shares) = &manifest.shards {
        let owed = shard::drop_local_snapshot(
            &shard::local_snapshot_dir(root),
            &space(&tenant),
            &shares.id,
            &shares.digests,
            || delete(&tenant, &dir, Some(&manifest)),
        )?;
        if let Some((_, owed)) = owed {
            let _ = std::fs::remove_file(owed);
        }
    } else {
        delete(&tenant, &dir, Some(&manifest))?;
    }
    Ok(())
}
