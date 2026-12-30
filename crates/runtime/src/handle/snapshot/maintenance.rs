//! Disk-only access to names.
use super::*;

pub(super) fn read_manifest(dir: &Path) -> std::io::Result<Manifest> {
    serde_json::from_slice(&std::fs::read(dir.join(MANIFEST))?).map_err(std::io::Error::other)
}

/// Gives back a name; what its shares have in common with others stays.
pub(super) fn delete(
    root: &Path,
    dir: &Path,
    manifest: &Manifest,
) -> std::io::Result<Option<(String, PathBuf)>> {
    let owed = if let Some(shares) = &manifest.shards {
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
