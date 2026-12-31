//! LRU-bounded on-disk blob cache (`<cache root>/blobs/<xxh3>`).
//!
//! Stores layout-transformed weight slices produced by [`crate::recipe::TensorRecipe`]
//! when a checkpoint's on-disk block layout does not directly satisfy a consumer's
//! `(Split, LayoutReq)` (for example, an unaligned TP cut of a tiled tensor or a
//! `ColMajor` transpose).
//!
//! Each entry is written whole under a name of its own, then renamed, and
//! verified on read with an embedded 128-bit XXH3 checksum. It is not synced: a
//! power cut may leave a renamed file short, or of its length with zeroes where
//! its bytes were not written yet, and the checksum reads either as missing, so
//! the entry is built again. Eviction is LRU by file mtime, refreshed on every
//! cache hit.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::SystemTime;

use xxhash_rust::xxh3::xxh3_128;

use crate::error::Error;

/// The disk budget of a cache root's blob store: transformed weight slices
/// are weight-sized, so it holds a large model's repacked planes (64 GiB).
pub const MAX_BYTES: u64 = 64 << 30;

/// The subdirectory of a cache root its blob store keeps.
pub const DIR: &str = "blobs";

const MAGIC: &[u8; 8] = b"PIEBLOB1";
const HEADER_BYTES: usize = 8 + 8 + 16;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// 128-bit XXH3 content-addressed key for a transformed weight blob.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BlobKey(pub u128);

impl BlobKey {
    /// Derives a deterministic 128-bit key from an arbitrary byte slice.
    #[must_use]
    pub fn of(bytes: &[u8]) -> Self {
        Self(xxh3_128(bytes))
    }

    /// Lowercase 32-hex-character filename stem.
    #[must_use]
    pub fn hex(self) -> String {
        format!("{:032x}", self.0)
    }
}

impl std::fmt::Display for BlobKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:032x}", self.0)
    }
}

/// An eviction frees one part in this many of the budget past what it must,
/// so a full store lists its directory once for that many bytes written, not
/// once for each file.
const EVICTION_SLACK: u64 = 16;

/// LRU-bounded disk cache under `<cache root>/blobs/`.
///
/// The bytes it holds are counted once, at its first write, and kept from then
/// on by what it writes and removes (its clones share the count). Another
/// process on the same directory is not seen: its writes let the directory
/// pass the budget by as much, until this store's own writes reach it or a
/// store opened later counts them, and its evictions leave the count high,
/// which costs a listing. Nothing is evicted early: an eviction lists the
/// directory and goes by what is there.
#[derive(Debug, Clone)]
pub struct BlobStore {
    dir: PathBuf,
    max_bytes: u64,
    /// The bytes of its `.blob` files, once counted.
    held: Arc<Mutex<Option<u64>>>,
    /// How often its directory was listed.
    #[cfg(test)]
    listings: Arc<AtomicU64>,
}

/// A stored blob, as a listing of its directory finds it.
struct Entry {
    modified: SystemTime,
    len: u64,
    path: PathBuf,
}

fn io_err(err: std::io::Error) -> Error {
    Error::Checkpoint(format!("blob cache io: {err}"))
}

impl BlobStore {
    /// Opens (creating if needed) a blob store at `dir` bounded to `max_bytes`.
    pub fn open(dir: impl Into<PathBuf>, max_bytes: u64) -> Result<Self, Error> {
        let dir = dir.into();
        fs::create_dir_all(&dir).map_err(io_err)?;
        Ok(Self {
            dir,
            max_bytes,
            held: Arc::default(),
            #[cfg(test)]
            listings: Arc::default(),
        })
    }

    /// Opens the store of the cache root `root` (its [`DIR`]), bounded to
    /// [`MAX_BYTES`].
    pub fn under(root: &Path) -> Result<Self, Error> {
        Self::open(root.join(DIR), MAX_BYTES)
    }

    /// Opens the store of the default `<os_cache>/pie` cache root.
    pub fn default_home() -> Result<Self, Error> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let cache_root = dirs::cache_dir()
                .map(|d| d.join("pie"))
                .unwrap_or_else(|| std::env::temp_dir().join("pie"));
            Self::under(&cache_root)
        }
        #[cfg(target_arch = "wasm32")]
        {
            Err(Error::Checkpoint(
                "blob disk cache is unavailable on wasm32".into(),
            ))
        }
    }

    /// Backing directory path.
    #[must_use]
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Configured LRU disk budget in bytes.
    #[must_use]
    pub const fn max_bytes(&self) -> u64 {
        self.max_bytes
    }

    /// Path of the blob file for `key`.
    #[must_use]
    pub fn path_of(&self, key: BlobKey) -> PathBuf {
        self.dir.join(format!("{}.blob", key.hex()))
    }

    /// Reads and checksum-verifies `key`, touching its mtime on hit for LRU.
    /// A corrupt or truncated file is removed and reported as a cache miss.
    #[allow(
        clippy::disallowed_methods,
        reason = "a file cache: the tab has no file system, so the read fails before the clock"
    )]
    pub fn get(&self, key: BlobKey) -> Result<Option<Vec<u8>>, Error> {
        let path = self.path_of(key);
        let raw = match fs::read(&path) {
            Ok(bytes) => bytes,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(err) => return Err(io_err(err)),
        };
        if raw.len() < HEADER_BYTES || &raw[..8] != MAGIC {
            self.discard(&path, raw.len() as u64);
            return Ok(None);
        }
        let len = u64::from_le_bytes(raw[8..16].try_into().expect("8-byte length")) as usize;
        let expected_hash = u128::from_le_bytes(raw[16..32].try_into().expect("16-byte hash"));
        let payload = &raw[HEADER_BYTES..];
        if payload.len() != len || xxh3_128(payload) != expected_hash {
            self.discard(&path, raw.len() as u64);
            return Ok(None);
        }
        // Refresh mtime for LRU ordering (best-effort on read-only filesystems).
        if let Ok(file) = fs::OpenOptions::new().write(true).open(&path) {
            let _ = file.set_modified(SystemTime::now());
        }
        Ok(Some(payload.to_vec()))
    }

    /// Removes the unreadable blob at `path`, of `len` bytes.
    fn discard(&self, path: &Path, len: u64) {
        let mut held = self.held.lock().expect("the count of bytes held poisoned");
        if fs::remove_file(path).is_ok() {
            *held = held.map(|held| held.saturating_sub(len));
        }
    }

    /// Atomically writes `payload` under `key` and evicts least-recently-used
    /// entries if total cache size exceeds `max_bytes`.
    pub fn put(&self, key: BlobKey, payload: &[u8]) -> Result<PathBuf, Error> {
        fs::create_dir_all(&self.dir).map_err(io_err)?;
        let final_path = self.path_of(key);
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_path = self.dir.join(format!(
            ".tmp-{}-{seq}-{}.blob",
            std::process::id(),
            key.hex()
        ));

        let hash = xxh3_128(payload);
        let len = payload.len() as u64;
        {
            let mut file = fs::File::create(&tmp_path).map_err(io_err)?;
            file.write_all(MAGIC).map_err(io_err)?;
            file.write_all(&len.to_le_bytes()).map_err(io_err)?;
            file.write_all(&hash.to_le_bytes()).map_err(io_err)?;
            file.write_all(payload).map_err(io_err)?;
        }
        let mut held = self.held.lock().expect("the count of bytes held poisoned");
        let replaced = fs::metadata(&final_path).map_or(0, |meta| meta.len());
        fs::rename(&tmp_path, &final_path).map_err(io_err)?;
        let now = match *held {
            Some(held) => (held + HEADER_BYTES as u64 + len).saturating_sub(replaced),
            None => self.total_bytes()?,
        };
        *held = Some(if self.max_bytes > 0 && now > self.max_bytes {
            self.evict_lru(&final_path)?
        } else {
            now
        });
        Ok(final_path)
    }

    /// Returns cached bytes for `key`, or computes them with `build`, stores
    /// them in the cache, and returns `(bytes, cache_hit)`.
    pub fn get_or_build(
        &self,
        key: BlobKey,
        build: impl FnOnce() -> Result<Vec<u8>, Error>,
    ) -> Result<(Vec<u8>, bool), Error> {
        if let Some(hit) = self.get(key)? {
            return Ok((hit, true));
        }
        let built = build()?;
        let _ = self.put(key, &built)?;
        Ok((built, false))
    }

    /// Total bytes currently occupied by `.blob` files in this store.
    pub fn total_bytes(&self) -> Result<u64, Error> {
        Ok(self.entries()?.iter().map(|entry| entry.len).sum())
    }

    /// Every blob in the directory (one being written is not one yet).
    fn entries(&self) -> Result<Vec<Entry>, Error> {
        #[cfg(test)]
        self.listings.fetch_add(1, Ordering::Relaxed);
        let mut entries = Vec::new();
        for entry in fs::read_dir(&self.dir).map_err(io_err)? {
            let entry = entry.map_err(io_err)?;
            let path = entry.path();
            if !path.extension().is_some_and(|e| e == "blob")
                || entry.file_name().to_string_lossy().starts_with('.')
            {
                continue;
            }
            let Ok(meta) = entry.metadata() else {
                continue;
            };
            entries.push(Entry {
                modified: meta.modified().unwrap_or(SystemTime::UNIX_EPOCH),
                len: meta.len(),
                path,
            });
        }
        Ok(entries)
    }

    /// Removes the least recently used blobs, `keep` never, where the directory
    /// holds more than the budget: down to [`EVICTION_SLACK`] under it. The
    /// bytes left.
    fn evict_lru(&self, keep: &Path) -> Result<u64, Error> {
        let mut entries = self.entries()?;
        let mut total: u64 = entries.iter().map(|entry| entry.len).sum();
        if total <= self.max_bytes {
            return Ok(total);
        }
        let target = self.max_bytes - self.max_bytes / EVICTION_SLACK;
        // Oldest mtime first.
        entries.sort_by_key(|entry| entry.modified);
        for entry in entries {
            if total <= target {
                break;
            }
            if entry.path != keep && fs::remove_file(&entry.path).is_ok() {
                total = total.saturating_sub(entry.len);
            }
        }
        Ok(total)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn blob_store_round_trip_corruption_recovery_and_lru_eviction() {
        let dir = tempfile::tempdir().expect("tempdir");
        // Budget enough for two 128-byte blobs (128 + 32 header = 160 B each -> 320 B),
        // but NOT three (480 B).
        let store = BlobStore::open(dir.path(), 360).expect("open store");

        let k1 = BlobKey::of(b"blob-1");
        let k2 = BlobKey::of(b"blob-2");
        let k3 = BlobKey::of(b"blob-3");
        let p1 = vec![0x11u8; 128];
        let p2 = vec![0x22u8; 128];
        let p3 = vec![0x33u8; 128];

        let (b1, hit1) = store.get_or_build(k1, || Ok(p1.clone())).expect("put k1");
        assert!(!hit1);
        assert_eq!(b1, p1);

        // Give k2 a strictly newer mtime than k1.
        std::thread::sleep(Duration::from_millis(15));
        let (b2, hit2) = store.get_or_build(k2, || Ok(p2.clone())).expect("put k2");
        assert!(!hit2);
        assert_eq!(b2, p2);

        // Touch k1 via a cache hit so k2 becomes the LRU victim.
        std::thread::sleep(Duration::from_millis(15));
        let (b1_hit, hit1_again) = store
            .get_or_build(k1, || panic!("should hit cache"))
            .expect("hit k1");
        assert!(hit1_again);
        assert_eq!(b1_hit, p1);

        // Insert k3: total would be 480 > 360, so k2 (oldest) must be evicted while k1 stays.
        std::thread::sleep(Duration::from_millis(15));
        store.put(k3, &p3).expect("put k3");
        assert!(store.total_bytes().expect("size") <= 360);
        assert!(store.get(k2).expect("k2 evicted").is_none());
        assert_eq!(store.get(k1).expect("k1 kept"), Some(p1));
        assert_eq!(store.get(k3).expect("k3 kept"), Some(p3.clone()));

        // Corrupt k3 on disk -> detected as miss and cleaned up.
        let path3 = store.path_of(k3);
        let mut raw = fs::read(&path3).expect("read k3");
        let last = raw.len() - 1;
        raw[last] ^= 0xFF;
        fs::write(&path3, &raw).expect("corrupt k3");
        assert!(store.get(k3).expect("corrupt miss").is_none());
        assert!(!path3.exists());
    }

    /// What a power cut leaves of a renamed file whose bytes were not all
    /// written: short, or of its length with zeroes from some page on.
    #[test]
    fn a_blob_a_power_cut_left_short_or_zeroed_is_built_again() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = BlobStore::open(dir.path(), MAX_BYTES).expect("open store");
        let key = BlobKey::of(b"plane");
        let payload: Vec<u8> = (0..20_000u32).map(|i| (i % 251) as u8 + 1).collect();
        let whole = {
            store.put(key, &payload).expect("put");
            fs::read(store.path_of(key)).expect("read back")
        };
        let zeroed_from = |at: usize| {
            let mut raw = whole.clone();
            raw[at..].fill(0);
            raw
        };
        for (what, left) in [
            ("nothing written", Vec::new()),
            ("cut inside its header", whole[..HEADER_BYTES - 1].to_vec()),
            ("cut at its header", whole[..HEADER_BYTES].to_vec()),
            ("cut inside its payload", whole[..4096].to_vec()),
            ("its last byte missing", whole[..whole.len() - 1].to_vec()),
            ("all zeroes at its length", zeroed_from(0)),
            ("its header alone, zeroes after", zeroed_from(HEADER_BYTES)),
            ("its first page, zeroes after", zeroed_from(4096)),
            ("its last page zeroes", zeroed_from(16_384)),
        ] {
            fs::write(store.path_of(key), &left).expect("leave it so");
            assert!(store.get(key).expect("read").is_none(), "{what}: a miss");
            fs::write(store.path_of(key), &left).expect("leave it so");
            let (bytes, hit) = store
                .get_or_build(key, || Ok(payload.clone()))
                .expect("built again");
            assert!(!hit, "{what}: built, not read");
            assert_eq!(bytes, payload, "{what}");
            assert_eq!(fs::read(store.path_of(key)).expect("read"), whole, "{what}");
        }
    }

    #[test]
    fn a_store_lists_its_directory_once_however_many_blobs_it_writes() {
        let dir = tempfile::tempdir().expect("tempdir");
        let blob = 32 + HEADER_BYTES as u64;
        let key = |i: u32| BlobKey::of(&i.to_le_bytes());
        let earlier = BlobStore::open(dir.path(), 1000 * blob).expect("open store");
        for i in 0..10 {
            earlier.put(key(i), &[i as u8; 32]).expect("put");
        }
        let store = BlobStore::open(dir.path(), 1000 * blob).expect("open store");
        let listed = || store.listings.load(Ordering::Relaxed);
        for i in 10..500 {
            store.put(key(i), &[i as u8; 32]).expect("put");
        }
        assert_eq!(listed(), 1, "counted at the first write alone");
        // Written again, removed as unreadable, written by a clone: counted.
        store.put(key(20), &[1; 32]).expect("put again");
        fs::write(store.path_of(key(30)), vec![0; blob as usize]).expect("damage");
        assert!(store.get(key(30)).expect("read").is_none());
        store.clone().put(key(500), &[2; 32]).expect("put");
        assert_eq!(*store.held.lock().expect("count"), Some(500 * blob));
        assert_eq!(listed(), 1);
        assert_eq!(store.total_bytes().expect("listed"), 500 * blob);

        // Past its budget it lists once for each slack's worth it frees.
        let before = listed();
        for i in 501..2_000 {
            store.put(key(i), &[i as u8; 32]).expect("put");
        }
        let evictions = listed() - before;
        assert!((1..=20).contains(&evictions), "{evictions} listings");
        let held = store.held.lock().expect("count").expect("counted");
        assert_eq!(held, store.total_bytes().expect("listed"));
        assert!(held <= 1000 * blob);
    }

    /// Two servers on one directory: neither sees what the other writes.
    #[test]
    fn a_store_beside_another_evicts_late_and_never_early() {
        let dir = tempfile::tempdir().expect("tempdir");
        let blob = 32 + HEADER_BYTES as u64;
        let key = |i: u32| BlobKey::of(&i.to_le_bytes());
        let open = || BlobStore::open(dir.path(), 100 * blob).expect("open store");
        let (one, other) = (open(), open());
        one.put(key(0), &[0; 32]).expect("put");
        for i in 1..=60 {
            other.put(key(i), &[1; 32]).expect("put");
        }
        for i in 61..=110 {
            one.put(key(i), &[2; 32]).expect("put");
        }
        assert_eq!(
            one.total_bytes().expect("listed"),
            111 * blob,
            "late: the budget is passed by what the other wrote unseen"
        );
        // The other's own count reaches the budget first, and what it lists is
        // what is there.
        for i in 111..=151 {
            other.put(key(i), &[3; 32]).expect("put");
        }
        assert!(other.total_bytes().expect("listed") <= 100 * blob);
        // The first still counts what the other evicted: past the budget by its
        // count and not by the directory, it lists, and evicts nothing.
        let there = one.total_bytes().expect("listed");
        *one.held.lock().expect("count") = Some(100 * blob);
        one.put(key(200), &[4; 32]).expect("put");
        assert_eq!(one.total_bytes().expect("listed"), there + blob);
        assert_eq!(*one.held.lock().expect("count"), Some(there + blob));
    }
}
