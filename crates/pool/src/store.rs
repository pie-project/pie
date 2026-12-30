//! Where a pool keeps every page it is sent, beyond what its memory holds: a
//! directory of its own ([`Dir`]). A page is an opaque blob by key; a store
//! that opens again holds what it held.

use std::collections::HashSet;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use transport::tcp::Key;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

pub trait Store: Send + Sync {
    /// Keeps each blob under its key; on error, any of them may be kept.
    fn put(&self, pages: &[(Key, Vec<u8>)]) -> Result<(), String>;
    /// The blobs under `keys`, in order; `None` for one not held.
    fn get(&self, keys: &[Key]) -> Vec<Option<Vec<u8>>>;
    /// Every key held.
    fn keys(&self) -> Vec<Key>;
}

pub(crate) fn hex(key: &Key) -> String {
    key.iter().map(|b| format!("{b:02x}")).collect()
}

fn unhex(name: &str) -> Option<Key> {
    if name.len() != 64 {
        return None;
    }
    let mut key = [0u8; 32];
    for (i, byte) in key.iter_mut().enumerate() {
        *byte = u8::from_str_radix(name.get(2 * i..2 * i + 2)?, 16).ok()?;
    }
    Some(key)
}

/// A directory of files, one per page, named by its key: each written
/// whole before it is named, so a crash leaves no torn page.
pub struct Dir {
    dir: std::path::PathBuf,
    keys: Mutex<HashSet<Key>>,
}

impl Dir {
    pub fn open(dir: std::path::PathBuf) -> std::io::Result<Self> {
        std::fs::create_dir_all(&dir)?;
        let mut keys = HashSet::new();
        for entry in std::fs::read_dir(&dir)? {
            let name = entry?.file_name();
            if let Some(key) = name.to_str().and_then(unhex) {
                keys.insert(key);
            }
        }
        Ok(Self {
            dir,
            keys: Mutex::new(keys),
        })
    }

    fn write(&self, key: &Key, blob: &[u8]) -> std::io::Result<()> {
        use std::io::Write;
        let name = hex(key);
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = self
            .dir
            .join(format!(".{name}.{}.{seq}.tmp", std::process::id()));
        let write_res = (|| -> std::io::Result<()> {
            let mut file = std::fs::File::create(&tmp)?;
            file.write_all(blob)?;
            file.sync_data()?;
            std::fs::rename(&tmp, self.dir.join(&name))?;
            Ok(())
        })();
        if write_res.is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
        write_res?;
        self.keys.lock().unwrap().insert(*key);
        Ok(())
    }
}

impl Store for Dir {
    fn put(&self, pages: &[(Key, Vec<u8>)]) -> Result<(), String> {
        for (key, blob) in pages {
            self.write(key, blob)
                .map_err(|e| format!("writing a page to {}: {e}", self.dir.display()))?;
        }
        Ok(())
    }

    fn get(&self, keys: &[Key]) -> Vec<Option<Vec<u8>>> {
        keys.iter()
            .map(|key| {
                let path = self.dir.join(hex(key));
                match std::fs::read(&path) {
                    Ok(blob) => Some(blob),
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
                    Err(error) => {
                        tracing::warn!(path = %path.display(), %error, "a kept page not read");
                        None
                    }
                }
            })
            .collect()
    }

    fn keys(&self) -> Vec<Key> {
        self.keys.lock().unwrap().iter().copied().collect()
    }
}

#[cfg(test)]
mod dir_tests {
    use std::sync::Arc;

    use super::*;

    #[test]
    fn concurrent_writes_to_same_key_do_not_race_on_tmp_file() {
        let dir_path = std::env::temp_dir().join(format!(
            "pie-pool-dir-race-{}-{}",
            std::process::id(),
            TMP_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir_path);
        let store = Arc::new(Dir::open(dir_path.clone()).expect("open dir store"));
        let key = [0x42u8; 32];

        let mut handles = Vec::new();
        for tid in 0..8u8 {
            let s = Arc::clone(&store);
            handles.push(std::thread::spawn(move || {
                for iter in 0..16u8 {
                    let payload = vec![tid.wrapping_mul(17).wrapping_add(iter); 64];
                    s.put(&[(key, payload)]).expect("concurrent dir write");
                }
            }));
        }
        for h in handles {
            h.join().expect("writer thread");
        }
        let got = store.get(&[key]).remove(0).expect("key present");
        assert_eq!(got.len(), 64);
        assert!(got.iter().all(|&b| b == got[0]), "no torn writes");
        let _ = std::fs::remove_dir_all(&dir_path);
    }
}
