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
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::TryRecvError;

use engine::error::{Error, Result};
use engine::wire::ShareKept;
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

/// A unit's slots' bytes.
pub(crate) type UnitBytes = Vec<Vec<u8>>;

/// The bytes a save or load holds between the device and its disk, past
/// which the faster of the two waits.
const BACKLOG: u64 = 64 << 20;

fn bytes_of(unit: &UnitBytes) -> u64 {
    unit.iter().map(|slot| slot.len() as u64).sum()
}

fn hash_of(unit: &UnitBytes) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    for slot in unit {
        hasher.update(&(slot.len() as u64).to_le_bytes());
        hasher.update(slot);
    }
    *hasher.finalize().as_bytes()
}

fn cut_short() -> Error {
    Error::Invalid("snapshot store: a save was cut short".into())
}

/// A share being written, a unit at a time, beside the place it lands at.
struct Share {
    store: PathBuf,
    dir: PathBuf,
    tmp: PathBuf,
    index: Vec<Unit>,
    bytes: u64,
    fresh: u64,
}

impl Share {
    fn begin(root: &Path, snapshot: &str, shard: u32) -> Result<Share> {
        component(snapshot)?;
        let store = root.join(UNITS);
        let dir = share_dir(root, snapshot, shard);
        let tmp = dir.with_extension("tmp");
        std::fs::create_dir_all(&store).map_err(|e| io("making its units' directory", e))?;
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).map_err(|e| io("making a share's directory", e))?;
        Ok(Share {
            store,
            dir,
            tmp,
            index: Vec::new(),
            bytes: 0,
            fresh: 0,
        })
    }

    /// Lands `unit` and links it: under the store's lock together, so no
    /// drop finds it with no link.
    fn add(&mut self, unit: &UnitBytes) -> Result<()> {
        let (hash, len) = (hash_of(unit), bytes_of(unit));
        let file = self.store.join(hex(&hash));
        let _store = locked();
        if !file.exists() {
            let part = self.store.join(format!("part-{}", hex(&hash)));
            let mut out = std::fs::File::create(&part).map_err(|e| io("writing a unit", e))?;
            for slot in unit {
                out.write_all(slot).map_err(|e| io("writing a unit", e))?;
            }
            // Whole on the disk before its name is, so a unit found under its
            // name is linked as it stands, whatever became of its save.
            settle(&out).map_err(|e| io("writing a unit", e))?;
            std::fs::rename(&part, &file).map_err(|e| io("landing a unit", e))?;
            self.fresh += len;
        }
        std::fs::hard_link(&file, self.tmp.join(self.index.len().to_string()))
            .map_err(|e| io("linking a unit", e))?;
        self.bytes += len;
        self.index.push(Unit {
            hash,
            lens: unit.iter().map(|slot| slot.len() as u64).collect(),
        });
        Ok(())
    }

    fn root(&self) -> &Path {
        self.store.parent().unwrap_or(&self.store)
    }

    /// Makes the share outlast a power loss: its place in the snapshot's
    /// directory and each directory that leads there (the shares', the
    /// space's, the store's), then all that was settled before.
    fn flush(&self) -> std::io::Result<()> {
        for dir in self.dir.ancestors().skip(1).take(4) {
            settle_dir(dir)?;
        }
        flush_dir(&self.dir)
    }

    /// Puts the share in its place, unless its caller has gone (`held` is
    /// the writer's alone): checked under the store's lock, so a drop sent
    /// after the caller went finds the share or it never lands.
    fn land(&self, held: &Arc<AtomicU64>) -> Result<ShareKept> {
        let _writing = engine::writes::writing("a snapshot");
        let text = rmp_serde::to_vec(&self.index).map_err(|e| Error::Invalid(e.to_string()))?;
        let digest = *blake3::hash(&text).as_bytes();
        let _store = locked();
        if Arc::strong_count(held) == 1 {
            return Err(cut_short());
        }
        (|| -> std::io::Result<()> {
            let mut index = std::fs::File::create(self.tmp.join(INDEX))?;
            index.write_all(&text)?;
            settle(&index)?;
            settle_dir(&self.tmp)?;
            let _ = drop_dir(&self.dir);
            std::fs::rename(&self.tmp, &self.dir)?;
            self.flush().inspect_err(|_| {
                let _ = drop_dir(&self.dir);
            })
        })()
        .map_err(|e| io("landing a share", e))?;
        Ok((digest, self.bytes, self.fresh))
    }
}

/// A share kept as its units come, on a thread of its own: `snapshot`'s of
/// shard `shard` under `root`. Dropped before it landed, what it wrote goes.
pub(crate) struct Saving {
    // Goes before `units`, whose end sends the writer to land the share.
    held: Arc<AtomicU64>,
    units: Option<std::sync::mpsc::Sender<UnitBytes>>,
    writer: Option<std::thread::JoinHandle<Result<ShareKept>>>,
    kept: Option<ShareKept>,
    /// The units taken.
    pub(crate) taken: usize,
    /// The least a piece past a turn's first took.
    pub(crate) quickest: Option<std::time::Duration>,
}

impl Saving {
    pub(crate) fn begin(root: &Path, snapshot: &str, shard: u32, count: usize) -> Result<Saving> {
        let mut share = Share::begin(root, snapshot, shard)?;
        let (units, coming) = std::sync::mpsc::channel::<UnitBytes>();
        let held = Arc::new(AtomicU64::new(0));
        let written = Arc::clone(&held);
        let writer = std::thread::Builder::new()
            .name("snapshot-save".into())
            .spawn(move || {
                let kept = (|| {
                    for unit in &coming {
                        share.add(&unit)?;
                        written.fetch_sub(bytes_of(&unit), Ordering::AcqRel);
                    }
                    if share.index.len() != count {
                        return Err(cut_short());
                    }
                    share.land(&written)
                })();
                if kept.is_err() {
                    let _store = locked();
                    let index = std::mem::take(&mut share.index);
                    let _ = remove_share(share.root(), &share.tmp, index);
                }
                kept
            })
            .map_err(|e| io("starting a save", e))?;
        Ok(Saving {
            units: Some(units),
            held,
            writer: Some(writer),
            kept: None,
            taken: 0,
            quickest: None,
        })
    }

    /// Whether the disk has as much to write as it is given ahead.
    pub(crate) fn behind(&self) -> bool {
        self.held.load(Ordering::Acquire) >= BACKLOG
    }

    /// The share's next units; the writer's refusal is [`Self::kept`]'s.
    pub(crate) fn take(&mut self, units: Vec<UnitBytes>) {
        self.taken += units.len();
        if let Some(to) = &self.units {
            for unit in units {
                self.held.fetch_add(bytes_of(&unit), Ordering::AcqRel);
                let _ = to.send(unit);
            }
        }
    }

    /// Every unit given: what the share answers once it landed.
    pub(crate) fn kept(&mut self) -> Result<Option<ShareKept>> {
        self.units = None;
        if self
            .writer
            .as_ref()
            .is_some_and(|writer| writer.is_finished())
        {
            let writer = self.writer.take().expect("a writer that ended");
            self.kept = Some(
                writer
                    .join()
                    .map_err(|_| Error::Device("snapshot store: a save panicked".into()))??,
            );
        }
        Ok(self.kept)
    }

    /// Whether the writer ended with units still to come: it refused one.
    pub(crate) fn failed(&self) -> bool {
        self.units.is_some() && self.writer.as_ref().is_some_and(|w| w.is_finished())
    }
}

/// A share read ahead of the device on a thread of its own, its units in
/// order.
pub(crate) struct Loading {
    units: std::sync::mpsc::Receiver<Result<UnitBytes>>,
    held: Arc<AtomicU64>,
    count: usize,
    /// The units handed out.
    pub(crate) taken: usize,
    /// The least a piece past a turn's first took.
    pub(crate) quickest: Option<std::time::Duration>,
}

impl Loading {
    /// The `count` units `snapshot`'s share of shard `shard` keeps, once its
    /// index is the one `digest` names.
    pub(crate) fn begin(
        root: &Path,
        snapshot: &str,
        shard: u32,
        digest: [u8; 32],
        count: usize,
    ) -> Result<Loading> {
        component(snapshot)?;
        let (dir, snapshot) = (share_dir(root, snapshot, shard), snapshot.to_string());
        let (to, units) = std::sync::mpsc::channel();
        let held = Arc::new(AtomicU64::new(0));
        let ahead = Arc::clone(&held);
        std::thread::Builder::new()
            .name("snapshot-load".into())
            .spawn(move || {
                let index = match counted_index(&dir, &digest, &snapshot, shard, count) {
                    Ok(index) => index,
                    Err(error) => return drop(to.send(Err(error))),
                };
                for (at, unit) in index.iter().enumerate() {
                    let read = read_unit(&dir, at, unit, &snapshot, shard);
                    let refused = read.is_err();
                    ahead.fetch_add(read.as_ref().map_or(0, bytes_of), Ordering::AcqRel);
                    // A load let go takes nothing more.
                    if to.send(read).is_err() || refused {
                        return;
                    }
                    while ahead.load(Ordering::Acquire) >= BACKLOG && Arc::strong_count(&ahead) > 1
                    {
                        std::thread::sleep(std::time::Duration::from_millis(1));
                    }
                }
            })
            .map_err(|e| io("starting a load", e))?;
        Ok(Loading {
            units,
            held,
            count,
            taken: 0,
            quickest: None,
        })
    }

    /// The next units read, about `most` bytes of them: none where the disk
    /// is behind.
    pub(crate) fn next(&mut self, most: u64) -> Result<Vec<UnitBytes>> {
        let (mut units, mut bytes) = (Vec::new(), 0);
        while bytes < most {
            let unit = match self.units.try_recv() {
                Ok(unit) => unit?,
                Err(TryRecvError::Disconnected) if self.taken + units.len() < self.count => {
                    return Err(Error::Device(
                        "snapshot store: a load's reader ended before its last unit".into(),
                    ));
                }
                Err(_) => break,
            };
            bytes += bytes_of(&unit);
            units.push(unit);
        }
        self.held.fetch_sub(bytes, Ordering::AcqRel);
        self.taken += units.len();
        Ok(units)
    }
}

fn counted_index(
    dir: &Path,
    digest: &[u8; 32],
    snapshot: &str,
    shard: u32,
    count: usize,
) -> Result<Vec<Unit>> {
    let index = checked_index(dir, digest)?;
    if index.len() != count {
        return Err(Error::Invalid(format!(
            "snapshot store: shard {shard}'s share of `{snapshot}` keeps {} units, and {count} \
             are asked",
            index.len()
        )));
    }
    Ok(index)
}

fn read_unit(dir: &Path, at: usize, unit: &Unit, snapshot: &str, shard: u32) -> Result<UnitBytes> {
    let bytes = std::fs::read(dir.join(at.to_string())).map_err(|e| io("reading a unit", e))?;
    let mut rest = bytes.as_slice();
    let mut slots = Vec::with_capacity(unit.lens.len());
    for &len in &unit.lens {
        let (slot, tail) = rest
            .split_at_checked(usize::try_from(len).unwrap_or(usize::MAX))
            .ok_or_else(|| Error::Invalid("snapshot store: a unit is cut short".into()))?;
        slots.push(slot.to_vec());
        rest = tail;
    }
    if !rest.is_empty() || hash_of(&slots) != unit.hash {
        return Err(Error::Invalid(format!(
            "snapshot store: unit {at} of shard {shard}'s share of `{snapshot}` is not what was \
             kept"
        )));
    }
    Ok(slots)
}

fn checked_index(dir: &Path, digest: &[u8; 32]) -> Result<Vec<Unit>> {
    let text = std::fs::read(dir.join(INDEX)).map_err(|e| io("reading a share's index", e))?;
    if blake3::hash(&text).as_bytes() != digest {
        return Err(Error::Invalid(format!(
            "snapshot store: {} is not the share its save kept",
            dir.display()
        )));
    }
    rmp_serde::from_slice(&text).map_err(|e| Error::Invalid(e.to_string()))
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
    let shares = shards
        .into_iter()
        .zip(digests)
        .map(|(shard, digest)| {
            let digest =
                blake3::Hash::from_hex(digest).map_err(|e| Error::Invalid(e.to_string()))?;
            let dir = share_dir(&space, snapshot, shard);
            Ok((checked_index(&dir, digest.as_bytes())?, dir))
        })
        .collect::<Result<Vec<_>>>()?;
    let owed = unpublish().map_err(|e| io("removing the snapshot name", e))?;
    let _store = locked();
    for (index, dir) in shares {
        remove_share(&space, &dir, index)?;
    }
    Ok(owed)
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
    remove_share(root, &dir, index)
}

fn remove_share(root: &Path, dir: &Path, index: Vec<Unit>) -> Result<()> {
    drop_dir(dir).map_err(|e| io("removing a share", e))?;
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

/// Puts `file`'s bytes on the disk before anything written after them. On
/// Apple a sync flushes the drive's whole cache, some ms each: here the drive
/// only keeps the order, and one [`flush_dir`] makes all of it last.
#[cfg_attr(target_vendor = "apple", allow(unsafe_code))]
fn settle(file: &std::fs::File) -> std::io::Result<()> {
    #[cfg(target_vendor = "apple")]
    {
        use std::os::fd::AsRawFd;
        // SAFETY: `file` is open for the call, and the command takes no argument.
        if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_BARRIERFSYNC) } != -1 {
            return Ok(());
        }
        // A file system with no barrier: the flush itself.
    }
    file.sync_data()
}

/// [`settle`] for a directory's entries.
fn settle_dir(dir: &Path) -> std::io::Result<()> {
    if cfg!(target_vendor = "apple") {
        settle(&std::fs::File::open(dir)?)
    } else {
        flush_dir(dir)
    }
}

/// A directory's entries, on the disk for good, and on Apple whatever was
/// settled before them.
#[cfg(unix)]
fn flush_dir(dir: &Path) -> std::io::Result<()> {
    std::fs::File::open(dir)?.sync_all()
}

#[cfg(not(unix))]
fn flush_dir(_dir: &Path) -> std::io::Result<()> {
    // No handle on a directory to sync.
    Ok(())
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

    fn save(root: &Path, snapshot: &str, shard: u32, units: &[UnitBytes]) -> Result<ShareKept> {
        let mut saving = Saving::begin(root, snapshot, shard, units.len())?;
        saving.take(units.to_vec());
        loop {
            if let Some(kept) = saving.kept()? {
                return Ok(kept);
            }
            std::thread::yield_now();
        }
    }

    fn load(
        root: &Path,
        snapshot: &str,
        shard: u32,
        digest: &[u8; 32],
        count: usize,
    ) -> Result<Vec<UnitBytes>> {
        let mut loading = Loading::begin(root, snapshot, shard, *digest, count)?;
        let mut units = Vec::new();
        while units.len() < count {
            units.extend(loading.next(1)?);
        }
        Ok(units)
    }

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

    #[test]
    fn a_save_let_go_before_its_last_unit_leaves_nothing() {
        let root = root("cut");
        let units = vec![vec![vec![1u8; 8]], vec![vec![2u8; 4]]];
        let (digest, ..) = save(&root, "kept", 0, &units[..1]).unwrap();
        let mut saving = Saving::begin(&root, "cut", 0, 3).unwrap();
        saving.take(units.clone());
        let writer = saving.writer.take().unwrap();
        drop(saving);
        assert!(writer.join().unwrap().is_err());
        assert!(!share_dir(&root, "cut", 0).with_extension("tmp").exists());
        assert_eq!(std::fs::read_dir(root.join(UNITS)).unwrap().count(), 1);
        assert_eq!(load(&root, "kept", 0, &digest, 1).unwrap(), units[..1]);
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Its caller gone with every unit given, the share lands nowhere: the
    /// drop that follows may have passed already.
    #[test]
    fn a_save_let_go_before_it_lands_never_lands() {
        let root = root("late");
        let mut saving = Saving::begin(&root, "late", 0, 1).unwrap();
        let writer = saving.writer.take().unwrap();
        let store = locked();
        saving.take(vec![vec![vec![1u8; 8]]]);
        drop(saving);
        drop(store);
        assert!(writer.join().unwrap().is_err());
        assert!(!share_dir(&root, "late", 0).exists());
        assert_eq!(std::fs::read_dir(root.join(UNITS)).unwrap().count(), 0);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_save_its_disk_refuses_says_so_and_leaves_nothing() {
        let root = root("refused");
        let units = vec![vec![vec![1u8; 8]], vec![vec![2u8; 4]]];
        let mut saving = Saving::begin(&root, "a", 0, 3).unwrap();
        std::fs::remove_dir_all(root.join(UNITS)).unwrap();
        saving.take(units);
        while !saving.failed() {
            std::thread::yield_now();
        }
        assert!(saving.kept().is_err());
        assert!(!root.join(SHARES).join("a").exists());
        let _ = std::fs::remove_dir_all(&root);
    }
}
