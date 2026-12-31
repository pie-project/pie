use std::path::{Path, PathBuf};

/// A local supervisor can request a per-load reading without contacting Pie.
pub(super) struct WeightMemory {
    path: PathBuf,
    load: String,
    model: (u64, u64, u128),
    published: Option<u64>,
}

impl WeightMemory {
    pub(super) fn for_load(boot: &super::DeviceBoot, checkpoint: &Path) -> Option<Self> {
        let path = boot.weight_status.clone()?;
        let load = path.parent()?.file_name()?.to_str()?.to_owned();
        Some(Self {
            path,
            load,
            model: file_identity(checkpoint)?,
            published: None,
        })
    }

    pub(super) fn matches(&self, checkpoint: &Path) -> bool {
        file_identity(checkpoint) == Some(self.model)
    }

    pub(super) fn publish(&mut self, bytes: u64) {
        if self.published == Some(bytes) {
            return;
        }
        let pid = std::process::id();
        let (device, inode, modified) = self.model;
        let record = format!("{pid} {} {device} {inode} {modified} {bytes}\n", self.load);
        let written = write_atomic(&self.path, "partial", record);
        self.published = written.ok().map(|()| bytes);
        if self.published.is_none() {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

pub(super) fn write_atomic(path: &Path, extension: &str, text: String) -> std::io::Result<()> {
    let partial = path.with_added_extension(extension);
    let result = std::fs::write(&partial, text).and_then(|()| std::fs::rename(&partial, path));
    if result.is_err() {
        let _ = std::fs::remove_file(&partial);
    }
    result
}

impl Drop for WeightMemory {
    fn drop(&mut self) {
        if self.published.is_some() {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

#[cfg(unix)]
fn file_identity(checkpoint: &Path) -> Option<(u64, u64, u128)> {
    use std::os::unix::fs::MetadataExt;
    let metadata = checkpoint.metadata().ok()?;
    let modified = metadata
        .modified()
        .ok()?
        .duration_since(std::time::UNIX_EPOCH)
        .ok()?;
    metadata
        .is_file()
        .then_some((metadata.dev(), metadata.ino(), modified.as_nanos()))
}

#[cfg(not(unix))]
fn file_identity(_checkpoint: &Path) -> Option<(u64, u64, u128)> {
    None
}
