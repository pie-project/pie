//! The files a user's profile lies in: the file system's, or in a browser's
//! tab, which has none, the texts its page handed over ([`seed`]) and is told
//! to keep ([`seed`]'s `keep`).

use std::path::Path;

/// The text of the file at `path`; `None` where there is none.
#[must_use]
pub fn read(path: &Path) -> Option<String> {
    #[cfg(not(target_arch = "wasm32"))]
    return std::fs::read_to_string(path).ok();
    #[cfg(target_arch = "wasm32")]
    return tab::read(path);
}

/// `text` written at `path`, whole or not at all, the directories to it made.
pub fn write(path: &Path, text: &str) -> Result<(), String> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        write_whole(path, text.as_bytes()).map_err(|e| format!("{}: {e}", path.display()))
    }
    #[cfg(target_arch = "wasm32")]
    return tab::write(path, text);
}

/// How old a side file is that no writer holds any more: a write takes
/// seconds.
#[cfg(not(target_arch = "wasm32"))]
const SIDE_FILE_LEFT: std::time::Duration = std::time::Duration::from_secs(600);

/// `bytes` at `path`, whole or not at all: a reader never meets a half-written
/// file. They are written beside it, under a name no other writer takes (two
/// servers may share a folder), and renamed. A side file a dead writer
/// left goes with the next write.
#[cfg(not(target_arch = "wasm32"))]
pub fn write_whole(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write as _;
    let dir = match path.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => dir,
        _ => Path::new("."),
    };
    std::fs::create_dir_all(dir)?;
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    for beside in std::fs::read_dir(dir)?.flatten() {
        let side = beside.file_name();
        let side = side.to_string_lossy();
        let ours = (side.strip_prefix(&*name)).is_some_and(|rest| rest.ends_with(".partial"));
        let age = beside.metadata().and_then(|of| of.modified());
        if ours && age.is_ok_and(|at| at.elapsed().is_ok_and(|age| age > SIDE_FILE_LEFT)) {
            let _ = std::fs::remove_file(beside.path());
        }
    }
    // (a process of another container may have this one's id)
    let (side, mut file) = (0u32..)
        .find_map(|n| {
            let side = dir.join(format!("{name}.{}-{n}.partial", std::process::id()));
            match std::fs::File::create_new(&side) {
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => None,
                made => Some(made.map(|file| (side, file))),
            }
        })
        .expect("a name no writer holds")?;
    let written = file.write_all(bytes).and_then(|()| {
        drop(file);
        std::fs::rename(&side, path)
    });
    if written.is_err() {
        let _ = std::fs::remove_file(&side);
    }
    written
}

#[cfg(target_arch = "wasm32")]
pub use tab::seed;

#[cfg(target_arch = "wasm32")]
mod tab {
    use std::collections::BTreeMap;
    use std::path::{Path, PathBuf};
    use std::sync::Mutex;

    type Keep = fn(&Path, &str);

    static FILES: Mutex<(BTreeMap<PathBuf, String>, Option<Keep>)> =
        Mutex::new((BTreeMap::new(), None));

    /// States the file the page kept at `path` (`None`: none yet), and hands
    /// `keep` each text written from now on.
    pub fn seed(path: &Path, text: Option<String>, keep: Keep) {
        let mut files = FILES.lock().expect("the tab's files");
        files.1 = Some(keep);
        match text {
            Some(text) => files.0.insert(path.to_path_buf(), text),
            None => files.0.remove(path),
        };
    }

    pub(super) fn read(path: &Path) -> Option<String> {
        FILES.lock().expect("the tab's files").0.get(path).cloned()
    }

    pub(super) fn write(path: &Path, text: &str) -> Result<(), String> {
        let mut files = FILES.lock().expect("the tab's files");
        let keep = files
            .1
            .ok_or_else(|| format!("{}: this page keeps no files", path.display()))?;
        files.0.insert(path.to_path_buf(), text.to_string());
        drop(files);
        keep(path, text);
        Ok(())
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::{SIDE_FILE_LEFT, write, write_whole};

    /// Two writers of one file at once: whoever reads it meets one of the two
    /// whole. No side file stays, nor one a dead writer left.
    #[test]
    fn two_writers_of_a_file_leave_it_whole() {
        let dir = std::env::temp_dir().join(format!("pie-cache-{}", std::process::id()));
        let path = dir.join("pipelines.bin");
        write_whole(&path, &[0; 8]).expect("written");
        let left = dir.join("pipelines.bin.1-0.partial");
        let dead = std::fs::File::create(&left).expect("a side file");
        let long_ago = std::time::SystemTime::now() - 2 * SIDE_FILE_LEFT;
        dead.set_modified(long_ago).expect("its time");
        std::thread::scope(|scope| {
            for writer in 1..=2u8 {
                let path = &path;
                scope.spawn(move || {
                    let bytes = vec![writer; usize::from(writer) << 20];
                    for _ in 0..50 {
                        write_whole(path, &bytes).expect("written");
                        let read = std::fs::read(path).expect("read");
                        let (of, len) = (read[0], read.len());
                        assert_eq!(len, usize::from(of) << 20, "writer {of}'s length");
                        assert!(read.iter().all(|&byte| byte == of), "one writer's bytes");
                    }
                });
            }
        });
        let held: Vec<_> = (std::fs::read_dir(&dir).expect("the folder").flatten())
            .map(|entry| entry.file_name())
            .collect();
        std::fs::remove_dir_all(&dir).expect("removed");
        assert_eq!(held, ["pipelines.bin"]);
    }

    /// A writer killed midway (here by the kernel, at a limit on the files
    /// it writes) leaves the file as it was.
    #[test]
    #[cfg(unix)]
    fn a_writer_killed_midway_leaves_the_old_file_whole() {
        const AT: &str = "PIE_PROFILE_WRITER_AT";
        if let Some(at) = std::env::var_os(AT) {
            let _ = write(at.as_ref(), &"x = 1\n".repeat(1 << 18));
            unreachable!("killed before the write ends");
        }
        let dir = std::env::temp_dir().join(format!("pie-profile-{}", std::process::id()));
        let path = dir.join("device.toml");
        write(&path, "api = 1\n").expect("written");
        let out = std::process::Command::new("sh")
            .args(["-c", "ulimit -c 0; ulimit -f 8; exec \"$0\" \"$@\""])
            .arg(std::env::current_exe().expect("this test"))
            .arg("a_writer_killed_midway_leaves_the_old_file_whole")
            .env(AT, &path)
            .output()
            .expect("it runs itself");
        let read = std::fs::read_to_string(&path).expect("read");
        std::fs::remove_dir_all(&dir).expect("removed");
        assert_eq!(out.status.code(), None, "killed, not ended: {out:?}");
        assert_eq!(read, "api = 1\n", "the old text");
    }
}
