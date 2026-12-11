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

pub(super) fn target(
    root: &Path,
    tenant: &str,
    name: &str,
) -> Result<(PathBuf, PathBuf), HandleError> {
    let dir = dir_of(root, tenant, name)?;
    if !dir.exists() {
        return Err(no_snapshot(name));
    }
    Ok((tenant_dir(root, tenant), dir))
}

/// Gives back a name; what its pages share with others stays.
pub(super) fn delete(root: &Path, dir: &Path) -> std::io::Result<()> {
    let gone = root.join(format!("tmp-{}", Uuid::new_v4()));
    std::fs::rename(dir, &gone)?;
    let manifest: Option<Manifest> = std::fs::read(gone.join(MANIFEST))
        .ok()
        .and_then(|text| serde_json::from_slice(&text).ok());
    std::fs::remove_dir_all(&gone)?;
    if let Some(manifest) = manifest {
        unlink_unread(&root.join(SHARED).join(manifest.domain), &manifest.files)?;
    }
    Ok(())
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
        let path = entry.path().join(MANIFEST);
        let Ok(text) = std::fs::read(&path) else {
            continue;
        };
        let Ok(manifest) = serde_json::from_slice::<Manifest>(&text) else {
            continue;
        };
        let Ok(modified) = std::fs::metadata(path).and_then(|meta| meta.modified()) else {
            continue;
        };
        let last_used = modified
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis();
        out.push(json!({
            "name": name,
            "tokens": manifest.tokens,
            "bytes": manifest.bytes,
            "last_used": last_used,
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
    let (root, dir) = target(root, tenant, name)?;
    delete(&root, &dir)?;
    Ok(())
}
