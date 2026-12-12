//! A shard's share of handle snapshots, on its own machine's disk.
//!
//! Each unit (a page, or a whole record) lies once under `units/`, named by
//! its content, so turns of one conversation share what they share. A
//! snapshot's share is a directory `shares/<snapshot>/<shard>/` that appears
//! whole by a rename: its `index` (each unit's hash and its slots' lengths,
//! in order) and a hard link to each unit, so the disk gives a unit's space
//! back with the last snapshot that links it.

use std::io::Write;
use std::path::{Path, PathBuf};

use engine::error::{Error, Result};
use serde::{Deserialize, Serialize};

const UNITS: &str = "units";
const SHARES: &str = "shares";
const INDEX: &str = "index";

/// One save, drop or sweep at a time in this process: a unit's link count
/// is what says whether a share still reads it, and a unit just landed has
/// no share's link yet.
static STORE: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn locked() -> std::sync::MutexGuard<'static, ()> {
    STORE.lock().expect("the snapshot store lock poisoned")
}

/// Core instances hold a shared guard; offline maintenance takes it exclusively.
pub fn lock_store(root: &Path, shared: bool) -> std::io::Result<std::fs::File> {
    std::fs::create_dir_all(root)?;
    let file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(root.join(".store.lock"))?;
    if shared {
        file.lock_shared()?;
    } else {
        file.try_lock()?;
    }
    Ok(file)
}

/// What a share keeps of each unit: its content's hash and each slot's
/// bytes, in the order the unit's slots were read.
#[derive(Serialize, Deserialize)]
struct Unit {
    hash: [u8; 32],
    lens: Vec<u64>,
}

fn io(what: &str, error: std::io::Error) -> Error {
    Error::Device(format!("snapshot store: {what}: {error}"))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn share_dir(root: &Path, snapshot: &str, shard: u32) -> PathBuf {
    root.join(SHARES).join(snapshot).join(shard.to_string())
}

/// Whether `name` is one path component: a snapshot's directory is named
/// by the runtime, never a path into another.
pub(crate) fn component(name: &str) -> Result<()> {
    if name.is_empty() || name.contains(['/', '\\']) || name == "." || name == ".." {
        return Err(Error::Invalid(format!(
            "snapshot store: `{name}` is no name"
        )));
    }
    Ok(())
}

/// Keeps `units` (each a unit's slots' bytes) as `snapshot`'s share of
/// shard `shard` under `root`: the digest of its index, the bytes its units
/// take, and what of those were not on disk before.
pub(crate) fn save(
    root: &Path,
    snapshot: &str,
    shard: u32,
    units: &[Vec<Vec<u8>>],
) -> Result<([u8; 32], u64, u64)> {
    component(snapshot)?;
    let _store = locked();
    let store = root.join(UNITS);
    let dir = share_dir(root, snapshot, shard);
    let tmp = dir.with_extension("tmp");
    std::fs::create_dir_all(&store).map_err(|e| io("making its units' directory", e))?;
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).map_err(|e| io("making a share's directory", e))?;
    let (mut index, mut bytes, mut fresh) = (Vec::with_capacity(units.len()), 0u64, 0u64);
    let kept = (|| -> Result<()> {
        for (at, slots) in units.iter().enumerate() {
            let mut hasher = blake3::Hasher::new();
            for slot in slots {
                hasher.update(&(slot.len() as u64).to_le_bytes());
                hasher.update(slot);
            }
            let hash = *hasher.finalize().as_bytes();
            let len: u64 = slots.iter().map(|slot| slot.len() as u64).sum();
            let file = store.join(hex(&hash));
            if !file.exists() {
                let part = store.join(format!("part-{}", hex(&hash)));
                let mut out = std::fs::File::create(&part).map_err(|e| io("writing a unit", e))?;
                for slot in slots {
                    out.write_all(slot).map_err(|e| io("writing a unit", e))?;
                }
                out.sync_data().map_err(|e| io("writing a unit", e))?;
                std::fs::rename(&part, &file).map_err(|e| io("landing a unit", e))?;
                fresh += len;
            }
            std::fs::hard_link(&file, tmp.join(at.to_string()))
                .map_err(|e| io("linking a unit", e))?;
            bytes += len;
            index.push(Unit {
                hash,
                lens: slots.iter().map(|slot| slot.len() as u64).collect(),
            });
        }
        Ok(())
    })();
    if let Err(error) = kept {
        let _ = drop_dir(&tmp);
        return Err(error);
    }
    let text = rmp_serde::to_vec(&index).map_err(|e| Error::Invalid(e.to_string()))?;
    let digest = *blake3::hash(&text).as_bytes();
    let landed = (|| -> std::io::Result<()> {
        std::fs::write(tmp.join(INDEX), &text)?;
        std::fs::File::open(&tmp)?.sync_all()?;
        let _ = drop_dir(&dir);
        std::fs::rename(&tmp, &dir)
    })();
    if let Err(error) = landed {
        let _ = drop_dir(&tmp);
        return Err(io("landing a share", error));
    }
    Ok((digest, bytes, fresh))
}

/// The units `snapshot`'s share of shard `shard` keeps, each its slots'
/// bytes, once its index is the one `digest` names and it holds `count`.
pub(crate) fn load(
    root: &Path,
    snapshot: &str,
    shard: u32,
    digest: &[u8; 32],
    count: usize,
) -> Result<Vec<Vec<Vec<u8>>>> {
    component(snapshot)?;
    let dir = share_dir(root, snapshot, shard);
    let text = checked_index(&dir, digest)?;
    let index: Vec<Unit> =
        rmp_serde::from_slice(&text).map_err(|e| Error::Invalid(e.to_string()))?;
    if index.len() != count {
        return Err(Error::Invalid(format!(
            "snapshot store: shard {shard}'s share of `{snapshot}` keeps {} units, and {count} \
             are asked",
            index.len()
        )));
    }
    index
        .iter()
        .enumerate()
        .map(|(at, unit)| {
            let bytes =
                std::fs::read(dir.join(at.to_string())).map_err(|e| io("reading a unit", e))?;
            let mut hasher = blake3::Hasher::new();
            let mut rest = bytes.as_slice();
            let mut slots = Vec::with_capacity(unit.lens.len());
            for &len in &unit.lens {
                let (slot, tail) = rest
                    .split_at_checked(usize::try_from(len).unwrap_or(usize::MAX))
                    .ok_or_else(|| Error::Invalid("snapshot store: a unit is cut short".into()))?;
                hasher.update(&len.to_le_bytes());
                hasher.update(slot);
                slots.push(slot.to_vec());
                rest = tail;
            }
            if !rest.is_empty() || hasher.finalize().as_bytes() != &unit.hash {
                return Err(Error::Invalid(format!(
                    "snapshot store: unit {at} of shard {shard}'s share of `{snapshot}` is not \
                     what was kept"
                )));
            }
            Ok(slots)
        })
        .collect()
}

fn checked_index(dir: &Path, digest: &[u8; 32]) -> Result<Vec<u8>> {
    let text = std::fs::read(dir.join(INDEX)).map_err(|e| io("reading a share's index", e))?;
    if blake3::hash(&text).as_bytes() != digest {
        return Err(Error::Invalid(format!(
            "snapshot store: {} is not the share its save kept",
            dir.display()
        )));
    }
    Ok(text)
}

/// Gives back a snapshot only when every share named by its manifest is present here.
pub fn drop_local_snapshot<T>(
    root: &Path,
    space: &str,
    snapshot: &str,
    digests: &[String],
    unpublish: impl FnOnce() -> std::io::Result<T>,
) -> Result<T> {
    component(space)?;
    component(snapshot)?;
    let _guard = lock_store(root, false).map_err(|e| io("locking the store", e))?;
    let space = root.join(space);
    let missing = || {
        Error::Invalid("delete a snapshot not kept entirely here through its running server".into())
    };
    let mut shards = std::fs::read_dir(space.join(SHARES).join(snapshot))
        .map_err(|_| missing())?
        .map(|entry| {
            let entry = entry.ok()?;
            let name = entry.file_name();
            let shard = name.to_str()?.parse::<u32>().ok()?;
            (entry.file_type().ok()?.is_dir() && name == shard.to_string().as_str())
                .then_some(shard)
        })
        .collect::<Option<Vec<_>>>()
        .ok_or_else(missing)?;
    shards.sort_unstable();
    if digests.is_empty() || shards.len() != digests.len() {
        return Err(missing());
    }
    for (&shard, digest) in shards.iter().zip(digests) {
        let digest = blake3::Hash::from_hex(digest).map_err(|e| Error::Invalid(e.to_string()))?;
        checked_index(&share_dir(&space, snapshot, shard), digest.as_bytes())?;
    }
    let retired = unpublish().map_err(|e| io("removing the snapshot name", e))?;
    for shard in shards {
        drop_share(&space, snapshot, shard)?;
    }
    Ok(retired)
}

/// Gives back `snapshot`'s share of shard `shard`: its links, then each
/// unit no other share links.
pub(crate) fn drop_share(root: &Path, snapshot: &str, shard: u32) -> Result<()> {
    component(snapshot)?;
    let _store = locked();
    let dir = share_dir(root, snapshot, shard);
    let index = match std::fs::read(dir.join(INDEX)) {
        Ok(text) => rmp_serde::from_slice::<Vec<Unit>>(&text).unwrap_or_default(),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(io("reading a share's index", error)),
    };
    drop_dir(&dir).map_err(|e| io("removing a share", e))?;
    let store = root.join(UNITS);
    for unit in index {
        let file = store.join(hex(&unit.hash));
        if let Ok(meta) = std::fs::metadata(&file)
            && links(&meta) == 1
        {
            let _ = std::fs::remove_file(&file);
        }
    }
    if let Some(parent) = dir.parent() {
        // The snapshot's directory goes with its last share.
        let _ = std::fs::remove_dir(parent);
    }
    Ok(())
}

/// What a crash left in the store at `root` (each space's): units it was
/// writing, shares that never landed, and units no share links now.
pub(crate) fn sweep(root: &Path) -> std::io::Result<()> {
    let _store = locked();
    let spaces = match std::fs::read_dir(root) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        other => other?,
    };
    for space in spaces {
        let space = space?.path();
        if let Ok(snapshots) = std::fs::read_dir(space.join(SHARES)) {
            for snapshot in snapshots {
                let snapshot = snapshot?.path();
                for share in std::fs::read_dir(&snapshot)? {
                    let share = share?.path();
                    if share.extension().is_some_and(|ext| ext == "tmp") {
                        drop_dir(&share)?;
                    }
                }
                // A snapshot's directory goes with its last share.
                let _ = std::fs::remove_dir(&snapshot);
            }
        }
        if let Ok(units) = std::fs::read_dir(space.join(UNITS)) {
            for unit in units {
                let unit = unit?;
                if unit.file_name().to_string_lossy().starts_with("part-")
                    || links(&unit.metadata()?) == 1
                {
                    std::fs::remove_file(unit.path())?;
                }
            }
        }
    }
    Ok(())
}

fn drop_dir(dir: &Path) -> std::io::Result<()> {
    match std::fs::remove_dir_all(dir) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        other => other,
    }
}

#[cfg(unix)]
fn links(meta: &std::fs::Metadata) -> u64 {
    use std::os::unix::fs::MetadataExt;
    meta.nlink()
}

#[cfg(not(unix))]
fn links(_meta: &std::fs::Metadata) -> u64 {
    // No link counts: a unit stays until its store is swept.
    2
}

#[cfg(test)]
mod tests {
    use super::*;

    fn root(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("pie-shard-snap-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn a_share_reads_back_what_it_kept_and_shares_its_units() {
        let root = root("share");
        let units = vec![vec![vec![1u8; 8]], vec![vec![2u8; 4], vec![3u8; 12]]];
        let (digest, bytes, fresh) = save(&root, "a", 0, &units).unwrap();
        assert_eq!((bytes, fresh), (24, 24));
        assert_eq!(load(&root, "a", 0, &digest, 2).unwrap(), units);
        // A second snapshot of the same bytes writes nothing new.
        let (again, _, fresh) = save(&root, "b", 0, &units).unwrap();
        assert_eq!((again, fresh), (digest, 0));
        drop_share(&root, "a", 0).unwrap();
        assert_eq!(load(&root, "b", 0, &digest, 2).unwrap(), units);
        drop_share(&root, "b", 0).unwrap();
        assert_eq!(std::fs::read_dir(root.join(UNITS)).unwrap().count(), 0);
        assert!(load(&root, "b", 0, &digest, 2).is_err());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn offline_drop_requires_every_local_share_and_no_active_shard() {
        let root = root("offline");
        let space = root.join("t00");
        let units = vec![vec![vec![1u8; 8]]];
        let other = vec![vec![vec![2u8; 16]]];
        let (a, ..) = save(&space, "a", 0, &units).unwrap();
        let (b, ..) = save(&space, "a", 7, &other).unwrap();
        save(&space, "keep", 0, &units).unwrap();
        let digests = vec![hex(&a), hex(&b)];
        let refuse_to_retire =
            || -> std::io::Result<()> { panic!("refused shares must keep their name") };
        assert!(drop_local_snapshot(&root, "t00", "a", &[hex(&a)], refuse_to_retire).is_err());
        assert!(drop_local_snapshot(&root, "t00", "keep", &digests, refuse_to_retire).is_err());
        assert!(
            drop_local_snapshot(&root, "t00", "a", &[hex(&a), hex(&a)], refuse_to_retire).is_err()
        );
        assert!(drop_local_snapshot(&root, "t01", "a", &digests, refuse_to_retire).is_err());
        let worker = lock_store(&root, true).unwrap();
        let second = lock_store(&root, true).unwrap();
        assert!(drop_local_snapshot(&root, "t00", "a", &digests, refuse_to_retire).is_err());
        drop(worker);
        assert!(drop_local_snapshot(&root, "t00", "a", &digests, refuse_to_retire).is_err());
        drop(second);
        assert_eq!(load(&space, "a", 0, &a, 1).unwrap(), units);
        assert_eq!(load(&space, "a", 7, &b, 1).unwrap(), other);
        assert!(
            drop_local_snapshot(&root, "t00", "a", &digests, || {
                Err::<(), _>(std::io::Error::other("cannot retire"))
            })
            .is_err()
        );
        assert_eq!(load(&space, "a", 0, &a, 1).unwrap(), units);
        drop_local_snapshot(&root, "t00", "a", &digests, || {
            assert_eq!(load(&space, "a", 0, &a, 1).unwrap(), units);
            assert_eq!(load(&space, "a", 7, &b, 1).unwrap(), other);
            Ok(())
        })
        .unwrap();
        assert!(!space.join(SHARES).join("a").exists());
        assert_eq!(load(&space, "keep", 0, &a, 1).unwrap(), units);
        #[cfg(unix)]
        assert_eq!(std::fs::read_dir(space.join(UNITS)).unwrap().count(), 1);
        drop_local_snapshot(&root, "t00", "keep", &[hex(&a)], || Ok(())).unwrap();
        #[cfg(unix)]
        assert_eq!(std::fs::read_dir(space.join(UNITS)).unwrap().count(), 0);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_crash_leaves_nothing_a_sweep_keeps() {
        let root = root("sweep");
        let space = root.join("t00");
        let units = vec![vec![vec![1u8; 8]], vec![vec![2u8; 4]]];
        let (digest, ..) = save(&space, "kept", 0, &units).unwrap();
        // A save the crash cut: a unit half written, a unit landed and
        // linked only from a share that never landed, and a lone unit.
        save(&space, "cut", 0, &[vec![vec![5u8; 6]]]).unwrap();
        let cut = share_dir(&space, "cut", 0);
        std::fs::rename(&cut, cut.with_extension("tmp")).unwrap();
        std::fs::write(space.join(UNITS).join("part-00"), [7u8; 3]).unwrap();
        std::fs::write(space.join(UNITS).join(hex(&[6u8; 32])), [6u8; 3]).unwrap();
        sweep(&root).unwrap();
        assert_eq!(load(&space, "kept", 0, &digest, 2).unwrap(), units);
        assert_eq!(std::fs::read_dir(space.join(UNITS)).unwrap().count(), 2);
        assert!(!space.join(SHARES).join("cut").exists());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_share_another_save_replaced_is_refused() {
        let root = root("digest");
        let (digest, ..) = save(&root, "a", 1, &[vec![vec![9u8; 3]]]).unwrap();
        save(&root, "a", 1, &[vec![vec![8u8; 3]]]).unwrap();
        assert!(load(&root, "a", 1, &digest, 1).is_err());
        assert!(save(&root, "../x", 1, &[]).is_err());
        let _ = std::fs::remove_dir_all(&root);
    }
}
