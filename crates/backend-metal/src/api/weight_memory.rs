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
        let partial = self.path.with_added_extension("partial");
        let written =
            std::fs::write(&partial, record).and_then(|()| std::fs::rename(&partial, &self.path));
        self.published = written.ok().map(|()| bytes);
        if self.published.is_none() {
            let _ = std::fs::remove_file(&partial);
            let _ = std::fs::remove_file(&self.path);
        }
    }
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

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::fs;
    use std::os::unix::fs::MetadataExt;

    #[test]
    fn private_weight_backing_replaces_only_changed_readings_and_clears_on_unload() {
        let pid = std::process::id();
        let run = std::env::temp_dir().join(format!("pie-weight-memory-{pid}"));
        fs::create_dir(&run).unwrap();
        let path = run.join("weight-memory.one");
        let beside = run.join("weight-memory.partial");
        fs::write(&beside, "another engine's").unwrap();
        let mut report = WeightMemory {
            path: path.clone(),
            load: "load".to_string(),
            model: (1, 2, 3),
            published: None,
        };

        let reading = |bytes| format!("{pid} load 1 2 3 {bytes}\n");
        report.publish(4096);
        assert_eq!(fs::read_to_string(&path).unwrap(), reading(4096));
        let first_inode = path.metadata().unwrap().ino();
        report.publish(4096);
        assert_eq!(path.metadata().unwrap().ino(), first_inode);
        report.publish(2048);
        assert_eq!(fs::read_to_string(&path).unwrap(), reading(2048));
        assert_ne!(path.metadata().unwrap().ino(), first_inode);

        drop(report);
        assert!(!path.exists());
        assert_eq!(fs::read_to_string(&beside).unwrap(), "another engine's");
        fs::remove_file(beside).unwrap();
        fs::remove_dir(run).unwrap();
    }
}
