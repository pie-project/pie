//! Snapshots: a working set kept on disk under a name, past its session and
//! its server.
//!
//! A snapshot is a directory, named for its tenant and its name, that appears
//! whole by a rename: its manifest, its recurrent state, and a file for each
//! kv page. Pages live once under `pages/`, by content, and are hard
//! linked in, so turns of one conversation share what they share, and the disk
//! gives its space back with the last link.
//!
//! On an engine whose shards keep their own memory (a VM pool), a snapshot's
//! bytes never pass the runtime: each shard keeps its share (its heads, its
//! layers) on its own machine's disk, as it keeps what it swaps, and the
//! manifest names each share by the digest its shard answered.

use std::collections::HashSet;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use uuid::Uuid;

use super::HandleError;
use super::held::{Held, Parts};
use crate::inferlet::ProcessId;
use crate::inferlet::host::working_set::Cursor;
use crate::planner::{self, Demand};
use crate::scheduler::{self, TierKind, TierMove};
use crate::store::kv::hash::Hash256;
use crate::store::kv::page_table::{ExportedPage, ExportedSet, HostKvSlotId, KvPageBacking};
use crate::store::kv::working_set::KvWorkingSet;
use crate::store::registry as store_registry;
use crate::store::rs::working_set::RsWorkingSet;
use crate::store::rs::{RsExport, RsGeometry, RsSlotId, RsUnits};

pub(crate) mod maintenance;

const VERSION: u32 = 2;
/// Names are file names here, written out in hex.
pub(crate) const MAX_NAME_BYTES: usize = 100;
/// Pages read or written at a time: each passes through host slots of the
/// tier live moves use.
const CHUNK_PAGES: usize = 64;
const SYNCS: usize = 8;
const MANIFEST: &str = "manifest.json";
const TOKENS: &str = "token-hashes.bin";
const STATE: &str = "state.bin";
const KV: &str = "kv";
const SHARED: &str = "pages";
/// A tenant's record of shares a save put on its shards and has not given
/// back, one empty file a save (`owed-<id>`): written before the shards
/// keep anything, removed once a manifest names the shares or the shards
/// gave them back.
const OWED: &str = "owed-";

static STORE: crate::slot::Slot<(PathBuf, u64, Arc<std::fs::File>)> = crate::slot::Slot::new();
/// One save, load or delete at a time: a page's link count is what says
/// whether it is still read.
static BUSY: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

pub(crate) fn configure(dir: PathBuf, budget: u64) -> anyhow::Result<()> {
    let guard = maintenance::lock(&dir, true)?;
    if let Err(error) = sweep(&dir) {
        tracing::warn!(%error, "snapshots: leftovers of a crash stay on disk");
    }
    let _ = STORE.set((dir, budget, Arc::new(guard)));
    Ok(())
}

/// The next boot states its own store, or none.
pub(crate) fn reset() {
    STORE.clear();
}

/// What a crash left: saves that never landed, deletes that never finished,
/// and pages nothing links now.
fn sweep(root: &Path) -> std::io::Result<()> {
    let tenants = match std::fs::read_dir(root) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        other => other?,
    };
    for tenant in tenants {
        let tenant = tenant?;
        // A tenant's directory; the local shards' store beside them keeps its own.
        if !tenant.file_name().to_string_lossy().starts_with('t') || !tenant.file_type()?.is_dir() {
            continue;
        }
        let tenant = tenant.path();
        for entry in std::fs::read_dir(&tenant)? {
            let entry = entry?;
            if entry.file_name().to_string_lossy().starts_with("tmp-") {
                std::fs::remove_dir_all(entry.path())?;
            }
        }
        let shared = match std::fs::read_dir(tenant.join(SHARED)) {
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            other => other?,
        };
        for domain in shared {
            for page in std::fs::read_dir(domain?.path())? {
                let page = page?;
                if links::count(&page.path(), &page.metadata()?)? == 1 {
                    std::fs::remove_file(page.path())?;
                }
            }
        }
    }
    Ok(())
}

/// A page file's hard link count and its identity on its volume: what
/// `nlink` and `ino` give on Unix, and the file information Windows keeps.
mod links {
    use std::fs::Metadata;
    use std::io;
    use std::path::Path;

    #[cfg(unix)]
    pub fn count(_: &Path, meta: &Metadata) -> io::Result<u64> {
        use std::os::unix::fs::MetadataExt;
        Ok(meta.nlink())
    }

    #[cfg(unix)]
    pub fn id(_: &Path, meta: &Metadata) -> io::Result<u64> {
        use std::os::unix::fs::MetadataExt;
        Ok(meta.ino())
    }

    #[cfg(windows)]
    fn info(path: &Path) -> io::Result<winapi_util::file::Information> {
        winapi_util::file::information(std::fs::File::open(path)?)
    }

    #[cfg(windows)]
    pub fn count(path: &Path, _: &Metadata) -> io::Result<u64> {
        Ok(info(path)?.number_of_links())
    }

    #[cfg(windows)]
    pub fn id(path: &Path, _: &Metadata) -> io::Result<u64> {
        Ok(info(path)?.file_index())
    }
}

fn store() -> Result<(PathBuf, u64), HandleError> {
    STORE
        .get()
        .map(|(root, budget, _)| (root, budget))
        .ok_or_else(|| HandleError::invalid("this server keeps no snapshots"))
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    version: u32,
    name: String,
    /// What says two runs' pages are one another's: the model and its layout.
    domain: String,
    page_tokens: u32,
    tokens: u64,
    bytes: u64,
    cursor: SavedCursor,
    page_len: u64,
    folded: u64,
    prompt_pages: u64,
    logged: Vec<u32>,
    /// Each page's key, where sealed.
    pages: Vec<Option<String>>,
    /// Each page's file under `pages/`, which holds what `kv/` links.
    files: Vec<String>,
    state: Option<SavedState>,
    /// Where the shards kept the pages and the state, when they did: then
    /// `files` is empty and `state` holds no bytes.
    #[serde(default)]
    shards: Option<SavedShards>,
}

/// A snapshot's shares, one a shard, kept on the shards' own disks.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SavedShards {
    /// The shares' name in the shards' stores.
    id: String,
    /// Each shard's digest of its share, in shard id order.
    digests: Vec<String>,
}

/// What writing a snapshot's pages came to.
struct Spent {
    files: Vec<String>,
    bytes: u64,
}

/// Where the rows end. What is folded is the manifest's `folded`, the one
/// length there is.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SavedCursor {
    tail: Option<u32>,
    reserved: u32,
    /// One past the highest slot written ([`Cursor::written`]).
    written: u32,
    /// One past the slots written without a gap ([`Cursor::readable`]).
    readable: u32,
    spans: Vec<(u32, u32, u32)>,
}

#[derive(PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SavedState {
    state_size: u64,
    buffer_page_tokens: u32,
    folded: bool,
    buffer: Vec<bool>,
    base: u32,
    frozen: u32,
    bytes: u64,
    /// The model's windowed layers are ring + buffer (CONTRACT-BC 19, 21):
    /// the record holds the rings and `buffer` is the window buffer's
    /// unfolded slots, saved as a recurrent state's are; no window table.
    #[serde(default)]
    window_state: bool,
    /// A hybrid's window-buffer table (CONTRACT-BC 19, 21), beside the rs
    /// list's `buffer`, its slots' bytes after the buffer's, and its base.
    #[serde(default)]
    window_buffer: Vec<bool>,
    #[serde(default)]
    window_base: u32,
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn unhex(text: &str) -> Option<Vec<u8>> {
    if !text.is_ascii() || !text.len().is_multiple_of(2) {
        return None;
    }
    (0..text.len() / 2)
        .map(|at| u8::from_str_radix(&text[at * 2..at * 2 + 2], 16).ok())
        .collect()
}

fn unhash(text: &str) -> Option<Hash256> {
    unhex(text)?.try_into().ok()
}

/// A tenant's space in each shard's own snapshot store: its directory's
/// name here, the store's place the shard's machine names for itself.
fn space(tenant_root: &Path) -> String {
    tenant_root
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default()
}

fn tenant_dir(root: &Path, tenant: &str) -> PathBuf {
    root.join(format!("t{}", hex(tenant.as_bytes())))
}

fn dir_of(root: &Path, tenant: &str, name: &str) -> Result<PathBuf, HandleError> {
    if name.is_empty() || name.len() > MAX_NAME_BYTES {
        return Err(HandleError::invalid(format!(
            "a snapshot's name must be 1 to {MAX_NAME_BYTES} bytes"
        )));
    }
    Ok(tenant_dir(root, tenant).join(format!("s{}", hex(name.as_bytes()))))
}

fn no_snapshot(name: &str) -> HandleError {
    HandleError::new(
        client::HandleErrorCode::Unknown,
        format!("no snapshot named `{name}`"),
    )
}

/// A save the snapshot store's budget refuses, by `over` bytes.
fn over_budget(over: u64) -> HandleError {
    HandleError::new(
        client::HandleErrorCode::SnapshotBudget,
        format!(
            "snapshots would pass the budget by {over} bytes; delete one, or raise \
             `[runtime] snapshot_budget`"
        ),
    )
}

/// A snapshot's last use, its manifest's: a save writes it, a load touches it.
fn last_used(manifest: &Path) -> Option<u128> {
    let modified = std::fs::metadata(manifest).ok()?.modified().ok()?;
    Some(
        modified
            .duration_since(std::time::UNIX_EPOCH)
            .ok()?
            .as_millis(),
    )
}

/// Marks `dir`'s snapshot used now; a snapshot not marked loads all the same.
async fn touch(dir: &Path) {
    let manifest = dir.join(MANIFEST);
    let touched = blocking(move || {
        std::fs::File::options()
            .write(true)
            .open(manifest)?
            .set_modified(std::time::SystemTime::now())
    })
    .await;
    if let Err(error) = touched {
        tracing::warn!(?error, "snapshot: its last use is not marked");
    }
}

fn failed(what: &str, error: impl std::fmt::Display) -> HandleError {
    HandleError::invalid(format!("{what}: {error}"))
}

/// Runs what touches the disk off the session's task.
async fn blocking<T: Send + 'static>(
    f: impl FnOnce() -> std::io::Result<T> + Send + 'static,
) -> Result<T, HandleError> {
    tokio::task::spawn_blocking(f)
        .await
        .map_err(|error| failed("the disk task", error))?
        .map_err(|error| failed("the snapshot store", error))
}

/// The bytes on disk under `root`, a linked file once.
fn used(root: &Path) -> std::io::Result<u64> {
    let (mut seen, mut bytes, mut dirs) = (HashSet::new(), 0, vec![root.to_path_buf()]);
    while let Some(dir) = dirs.pop() {
        let entries = match std::fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => return Err(error),
        };
        for entry in entries {
            let entry = entry?;
            let meta = entry.metadata()?;
            if meta.is_dir() {
                dirs.push(entry.path());
            } else if seen.insert(links::id(&entry.path(), &meta)?) {
                bytes += meta.len();
            }
        }
    }
    Ok(bytes)
}

fn alloc_slots(stores: &store_registry::Stores, n: usize) -> Result<Vec<u32>, HandleError> {
    let tier = tier_list(stores).is_some();
    store_registry::with_kv_lock(&stores.kv, "snapshot-host", |kv| {
        if tier {
            kv.alloc_tier_slots(n)
        } else {
            kv.alloc_host_slots(n)
        }
    })
    .map(|slots| slots.into_iter().map(|slot| slot.0).collect())
    .ok_or_else(|| HandleError::quota(format!("the host has no room for {n} kv pages")))
}

/// A shared pool's kv list shape, whose host slots are host tier slots
/// read and written by their refs (CONTRACT-BC 22); `None` for today's
/// pools.
fn tier_list(stores: &store_registry::Stores) -> Option<::engine::chunk::ShapeId> {
    let shared = stores.shared.as_ref()?;
    shared.lock().unwrap().list().map(|list| list.id)
}

/// [`read_pages`] on a shared pool: each page not on the host is copied
/// into a host tier slot first (from the device, or from disk), shape by
/// shape as `copy_slots` moves them, and every page's slot is read there.
async fn read_tier_pages(
    engine: usize,
    stores: &store_registry::Stores,
    list: ::engine::chunk::ShapeId,
    backings: &[KvPageBacking],
) -> Result<Vec<u8>, HandleError> {
    let off = backings
        .iter()
        .filter(|backing| !matches!(backing, KvPageBacking::Swapped(_)))
        .count();
    let scratch = alloc_slots(stores, off)?;
    let mut free = scratch.iter().copied();
    let (mut refs, mut device, mut disk) = (Vec::new(), Vec::new(), Vec::new());
    for backing in backings {
        let slot = match *backing {
            KvPageBacking::Swapped(slot) => slot.0,
            KvPageBacking::Resident(page) => {
                let slot = free.next().expect("a slot for each off the host");
                device.push((page.0, slot));
                slot
            }
            KvPageBacking::OnDisk(page) => {
                let slot = free.next().expect("a slot for each off the host");
                disk.push((page.0, slot));
                slot
            }
        };
        refs.push(slot);
    }
    let read = async {
        for (pairs, source) in [
            (device, None),
            (disk, Some(::engine::MemoryDomain::LocalDisk)),
        ] {
            if pairs.is_empty() {
                continue;
            }
            let (from, to) = pairs.into_iter().unzip();
            let copy = TierMove {
                kind: TierKind::KvSlots(list),
                tier: ::engine::MemoryDomain::HostPinned,
                out: true,
                device: from,
                slots: to,
                source,
            };
            let completion = scheduler::copy_tier_tracked(engine, &copy)
                .map_err(|error| failed("copying pages to the host", error))?;
            completion
                .wait()
                .await
                .map_err(|error| failed("copying pages to the host", error))?;
        }
        scheduler::read_tier_slots(engine, vec![(list, refs)])
            .await
            .map_err(|error| failed("reading pages", error))
    }
    .await;
    free_slots(stores, scratch);
    read
}

fn free_slots(stores: &store_registry::Stores, slots: Vec<u32>) {
    store_registry::with_kv_lock(&stores.kv, "snapshot-host", |kv| {
        kv.free_host_slots(slots.into_iter().map(HostKvSlotId).collect())
    });
}

/// Reads `page`'s run of backings out, a kind at a time, in their order.
async fn read_pages(
    engine: usize,
    stores: &store_registry::Stores,
    backings: &[KvPageBacking],
) -> Result<Vec<u8>, HandleError> {
    if let Some(list) = tier_list(stores) {
        return read_tier_pages(engine, stores, list, backings).await;
    }
    let scratch = alloc_slots(stores, backings.len())?;
    let read = async {
        let mut out: Vec<Vec<u8>> = vec![Vec::new(); backings.len()];
        let swapped: Vec<(usize, u32)> = backings
            .iter()
            .enumerate()
            .filter_map(|(at, backing)| match backing {
                KvPageBacking::Swapped(slot) => Some((at, slot.0)),
                _ => None,
            })
            .collect();
        let mut pieces: Vec<(Vec<usize>, Vec<u8>)> = Vec::new();
        if !swapped.is_empty() {
            let slots = swapped.iter().map(|&(_, slot)| slot).collect();
            let bytes = scheduler::read_host_kv(engine, slots).await;
            pieces.push((
                swapped.iter().map(|&(at, _)| at).collect(),
                bytes.map_err(|error| failed("reading host pages", error))?,
            ));
        }
        for tier in [true, false] {
            let run: Vec<(usize, u32)> = backings
                .iter()
                .enumerate()
                .filter_map(|(at, backing)| match (backing, tier) {
                    (KvPageBacking::Resident(id), true) => Some((at, id.0)),
                    (KvPageBacking::OnDisk(slot), false) => Some((at, slot.0)),
                    _ => None,
                })
                .collect();
            if run.is_empty() {
                continue;
            }
            let domain = if tier {
                scheduler::device_domain(engine)
            } else {
                ::engine::MemoryDomain::LocalDisk
            };
            let pages = run.iter().map(|&(_, page)| page).collect();
            let slots = scratch[..run.len()].to_vec();
            let bytes = scheduler::read_tier_kv(engine, domain, pages, slots).await;
            pieces.push((
                run.iter().map(|&(at, _)| at).collect(),
                bytes.map_err(|error| failed("reading pages", error))?,
            ));
        }
        for (indexes, bytes) in pieces {
            let each = bytes.len() / indexes.len().max(1);
            for (chunk, at) in bytes.chunks(each.max(1)).zip(indexes) {
                out[at] = chunk.to_vec();
            }
        }
        Ok::<_, HandleError>(out.concat())
    }
    .await;
    free_slots(stores, scratch);
    read
}

/// A set's recurrent state's bytes, and what the manifest says of it.
async fn read_state(
    engine: usize,
    rs: &RsWorkingSet,
    set: &RsExport,
) -> Result<(SavedState, Vec<u8>), HandleError> {
    let stores = store_registry::get(rs.model, rs.engine);
    let held: Vec<RsSlotId> = set.folded.iter().copied().collect();
    // A ring + buffer set's buffer is its window buffer's unfolded slots,
    // its rings in its record.
    let table = &set.buffer;
    let pages: Vec<RsSlotId> = table
        .iter()
        .chain(&set.wbuffer)
        .flatten()
        .copied()
        .collect();
    if !stores.rs.lock().unwrap().is_shared() {
        return Err(HandleError::invalid(
            "a state outside a shared pool is not saved to the host",
        ));
    }
    let bytes = read_tier_state(engine, &stores, &held, &pages).await?;
    Ok((saved_state(rs, set, bytes.len() as u64), bytes))
}

/// The bytes of a set's state on a shared pool (CONTRACT-BC 22): `held`
/// records, then `pages` rs list or window slots, each parked in a host tier
/// slot first where it is on the device (`copy_slots`, shape by shape), then
/// read there shape by shape (`read_tier_slots`) in [`RsStore::tier_refs`]
/// order. The host slots it took for the read are given back.
///
/// [`RsStore::tier_refs`]: crate::store::rs::RsStore::tier_refs
async fn read_tier_state(
    engine: usize,
    stores: &store_registry::Stores,
    held: &[RsSlotId],
    pages: &[RsSlotId],
) -> Result<Vec<u8>, HandleError> {
    let (copies, refs, scratch) = {
        let mut store = stores.rs.lock().unwrap();
        // Parked on the disk tier: read back with its process's restore.
        if held.iter().chain(pages).any(|&id| store.on_disk(id)) {
            return Err(HandleError::quota(
                "this recurrent state is parked on disk; it is read once its process is restored",
            ));
        }
        let off = |ids: &[RsSlotId], store: &crate::store::rs::RsStore| {
            ids.iter().filter(|&&id| !store.on_host(id)).count()
        };
        let (slots, buffer) = (off(held, &store), off(pages, &store));
        let scratch = store.take_host(slots, buffer).ok_or_else(|| {
            HandleError::quota("the host has no room to read this recurrent state out")
        })?;
        // Off the host, in order: records take the records `take_host`
        // gave first, list slots the slots after.
        let mut free = scratch.iter().copied();
        let mut moves = Vec::new();
        let rows: Vec<RsSlotId> = held
            .iter()
            .chain(pages)
            .map(|&id| {
                if store.on_host(id) {
                    id
                } else {
                    let row = free.next().expect("one row for each off the host");
                    moves.push((id, row));
                    row
                }
            })
            .collect();
        (store.tier_copies(&moves), store.tier_refs(&rows), scratch)
    };
    let read = async {
        for (shape, pairs) in copies {
            let (device, slots) = pairs.into_iter().unzip();
            let copy = TierMove {
                kind: TierKind::RsSlots(shape),
                tier: ::engine::MemoryDomain::HostPinned,
                out: true,
                device,
                slots,
                source: None,
            };
            let completion = scheduler::copy_tier_tracked(engine, &copy)
                .map_err(|error| failed("copying state to the host", error))?;
            completion
                .wait()
                .await
                .map_err(|error| failed("copying state to the host", error))?;
        }
        scheduler::read_tier_slots(engine, refs)
            .await
            .map_err(|error| failed("reading recurrent state", error))
    }
    .await;
    stores.rs.lock().unwrap().give_host(scratch);
    read
}

fn token_bytes(pages: &[ExportedPage]) -> Vec<u8> {
    let mut out = Vec::new();
    for page in pages {
        out.extend_from_slice(&(page.token_hashes.len() as u32).to_le_bytes());
        for hash in &page.token_hashes {
            match hash {
                Some(hash) => {
                    out.push(1);
                    out.extend_from_slice(hash);
                }
                None => out.push(0),
            }
        }
    }
    out
}

fn token_hashes(mut bytes: &[u8], pages: usize) -> Option<Vec<Vec<Option<Hash256>>>> {
    let mut out = Vec::with_capacity(pages);
    for _ in 0..pages {
        let (count, rest) = bytes.split_first_chunk::<4>()?;
        bytes = rest;
        let mut page = Vec::with_capacity(u32::from_le_bytes(*count) as usize);
        for _ in 0..u32::from_le_bytes(*count) {
            let (&flag, rest) = bytes.split_first()?;
            bytes = rest;
            if flag == 0 {
                page.push(None);
            } else {
                let (hash, rest) = bytes.split_first_chunk::<32>()?;
                bytes = rest;
                page.push(Some(*hash));
            }
        }
        out.push(page);
    }
    Some(out)
}

/// Keeps `held` under `name`. It stays as it was.
pub(super) async fn save(held: &Held, tenant: &str, name: &str) -> Result<Value, HandleError> {
    let (root, budget) = store()?;
    let dir = dir_of(&root, tenant, name)?;
    let tenant_root = tenant_dir(&root, tenant);
    let _busy = BUSY.lock().await;
    settle_owed(&tenant_root).await;
    if dir.exists() {
        return Err(HandleError::new(
            client::HandleErrorCode::InUse,
            format!("a snapshot named `{name}` exists"),
        ));
    }
    let Parts { kv, rs, cursor } = held.parts();
    let stores = store_registry::get(kv.model, kv.engine);
    // What is kept states the frozen length too, and a load takes it as
    // exact: a bound is not kept, and is refused before any byte is read.
    let exact = store_registry::with_kv_lock(&stores.kv, "snapshot-host", |store| {
        store.folded_exact(kv.id)
    })
    .map_err(|error| failed("reading the frozen length", error))?;
    if !exact {
        return Err(failed(
            "reading the frozen length",
            crate::store::kv::page_table::UNPLACED,
        ));
    }
    let (pin, set) = held.pinned().await.map_err(HandleError::moving)?;
    if let Some(lids) = vm_lids(&stores, &set) {
        let wrote = save_on_shards(
            held,
            &stores,
            set,
            lids,
            &tenant_root,
            &root,
            budget,
            name,
            dir,
        )
        .await;
        store_registry::with_kv_lock(&stores.kv, "snapshot-pin", |kv| kv.release_reader(pin));
        return wrote;
    }
    let wrote = async {
        let rs_set = match rs {
            Some(rs) => {
                // What is kept states the frozen length a fold the device
                // counts leaves: it settles first, and one that failed
                // refuses the save by name.
                crate::store::rs::device_folds_settled(&stores.rs, &[rs.id]).await;
                let set = stores.rs.lock().unwrap().export(rs.id);
                let set = set.map_err(|error| failed("reading recurrent state", error))?;
                Some((rs, set))
            }
            None => None,
        };
        let state = match &rs_set {
            Some((rs, set)) => Some(read_state(kv.engine, rs, set).await?),
            None => None,
        };
        let tmp = tenant_root.join(format!("tmp-{}", Uuid::new_v4()));
        let shared = tenant_root.join(SHARED).join(hex(&store_domain(&stores)));
        let (t, s) = (tmp.clone(), shared.clone());
        blocking(move || {
            std::fs::create_dir_all(t.join(KV))?;
            std::fs::create_dir_all(&s)
        })
        .await?;
        let mut created = Vec::new();
        // Written beside the pages, never shared: it counts in full.
        let state_len = state.as_ref().map_or(0, |(_, bytes)| bytes.len() as u64);
        let spent = write_pages(
            kv.engine,
            &stores,
            &set,
            &tmp,
            &shared,
            budget.saturating_sub(state_len),
            &root,
            &mut created,
        )
        .await;
        let result = match spent {
            Ok((files, bytes)) => {
                let spent = Spent { files, bytes };
                finish(
                    kv,
                    &stores,
                    cursor,
                    name,
                    set,
                    state,
                    spent,
                    None,
                    tmp.clone(),
                    dir,
                )
                .await
            }
            Err(error) => Err(error),
        };
        if result.is_err() {
            // The pages this save put down are linked from nothing once its
            // directory is gone: left there, they would count against the
            // budget until a restart sweeps them.
            let _ = blocking(move || {
                std::fs::remove_dir_all(&tmp)?;
                unlink_unread(&shared, &created)
            })
            .await;
        }
        result
    }
    .await;
    store_registry::with_kv_lock(&stores.kv, "snapshot-pin", |kv| kv.release_reader(pin));
    wrote
}

/// The shards' logical ids of `set`'s pages, where the shards keep their own
/// memory and every page is on the device; `None` where a snapshot's bytes
/// pass the runtime's host instead.
fn vm_lids(stores: &store_registry::Stores, set: &ExportedSet) -> Option<Vec<u32>> {
    let pages: Option<Vec<_>> = set
        .pages
        .iter()
        .map(|page| match page.backing {
            KvPageBacking::Resident(page) => Some(page),
            _ => None,
        })
        .collect();
    store_registry::with_kv_lock(&stores.kv, "snapshot-vm", |kv| kv.vm_lids(&pages?))
}

/// The state a set's record and buffers stand for, its bytes kept elsewhere.
fn saved_state(rs: &RsWorkingSet, set: &RsExport, bytes: u64) -> SavedState {
    SavedState {
        state_size: rs.geom.state_size,
        buffer_page_tokens: rs.geom.buffer_page_tokens,
        folded: set.folded.is_some(),
        buffer: set.buffer.iter().map(Option::is_some).collect(),
        base: set.base,
        frozen: set.frozen,
        bytes,
        window_state: crate::model::model().rs_caps().window_state,
        window_buffer: set.wbuffer.iter().map(Option::is_some).collect(),
        window_base: set.wbase,
    }
}

/// [`save`] where the shards keep the bytes: each keeps its share of the
/// pages, then the record and its buffers, unit by unit, on its own disk;
/// the manifest names the shares.
#[allow(clippy::too_many_arguments, reason = "one snapshot's parts")]
async fn save_on_shards(
    held: &Held,
    stores: &store_registry::Stores,
    set: ExportedSet,
    lids: Vec<u32>,
    tenant_root: &Path,
    root: &Path,
    budget: u64,
    name: &str,
    dir: PathBuf,
) -> Result<Value, HandleError> {
    let Parts { kv, rs, cursor } = held.parts();
    let mut units = vec![(::engine::wire::PageKind::Kv, lids)];
    let state =
        match rs {
            Some(rs) => {
                crate::store::rs::device_folds_settled(&stores.rs, &[rs.id]).await;
                let store = stores.rs.lock().unwrap();
                let set = store
                    .export(rs.id)
                    .map_err(|error| failed("reading recurrent state", error))?;
                units.extend(store.vm_units(&set).ok_or_else(|| {
                    HandleError::invalid("a recurrent state the shards do not name")
                })?);
                Some((rs, set))
            }
            None => None,
        };
    let have = {
        let root = root.to_path_buf();
        blocking(move || used(&root)).await?
    };
    let shards = space(tenant_root);
    let id = Uuid::new_v4().to_string();
    let owed = tenant_root.join(format!("{OWED}{id}"));
    {
        let owed = owed.clone();
        blocking(move || record_owed(&owed)).await?;
    }
    let saved = scheduler::save_slots(kv.engine, shards.clone(), id.clone(), units)
        .await
        .map_err(|error| failed("keeping the snapshot on its shards", error));
    // A share a shard keeps no longer once its shards gave it back; one
    // they did not stays owed, and the next save or delete gives it back.
    let dropped = || async {
        if scheduler::drop_slots(kv.engine, shards.clone(), id.clone())
            .await
            .is_ok()
        {
            let _ = std::fs::remove_file(&owed);
        }
    };
    let saved = match saved {
        Ok(saved) => saved,
        Err(error) => {
            dropped().await;
            return Err(error);
        }
    };
    let fresh: u64 = saved.iter().map(|&(_, _, fresh)| fresh).sum();
    if have + fresh > budget {
        dropped().await;
        return Err(over_budget(have + fresh - budget));
    }
    // What this save put down, as the host's path answers: a unit another
    // snapshot keeps costs nothing again.
    let bytes = fresh;
    let tmp = tenant_root.join(format!("tmp-{}", Uuid::new_v4()));
    let t = tmp.clone();
    blocking(move || std::fs::create_dir_all(t.join(KV))).await?;
    let finished = finish(
        kv,
        stores,
        cursor,
        name,
        set,
        state.map(|(rs, set)| (saved_state(rs, &set, 0), Vec::new())),
        Spent {
            files: Vec::new(),
            bytes,
        },
        Some(SavedShards {
            id: id.clone(),
            digests: saved.iter().map(|(digest, ..)| hex(digest)).collect(),
        }),
        tmp.clone(),
        dir,
    )
    .await;
    match finished {
        Ok(_) => {
            // The manifest names the shares now.
            let _ = std::fs::remove_file(&owed);
        }
        Err(_) => {
            let _ = blocking(move || std::fs::remove_dir_all(&tmp)).await;
            dropped().await;
        }
    }
    finished
}

fn record_owed(owed: &Path) -> std::io::Result<()> {
    let tenant = owed.parent().unwrap_or(owed);
    std::fs::create_dir_all(tenant)?;
    std::fs::File::create(owed)?.sync_all()?;
    sync_dir(tenant)
}

/// The shares a tenant's saves left owed (each its record and its id), past
/// those a manifest names, whose records go.
fn owed_shares(root: &Path) -> std::io::Result<Vec<(PathBuf, String)>> {
    let (mut owed, mut kept) = (Vec::new(), HashSet::new());
    let entries = match std::fs::read_dir(root) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(owed),
        other => other?,
    };
    for entry in entries {
        let entry = entry?;
        let file = entry.file_name().to_string_lossy().into_owned();
        if let Some(id) = file.strip_prefix(OWED) {
            owed.push((entry.path(), id.to_string()));
        } else if file.starts_with('s')
            && let Ok(text) = std::fs::read(entry.path().join(MANIFEST))
            && let Ok(manifest) = serde_json::from_slice::<Manifest>(&text)
            && let Some(shards) = manifest.shards
        {
            kept.insert(shards.id);
        }
    }
    owed.retain(|(file, id)| {
        let named = kept.contains(id);
        if named {
            let _ = std::fs::remove_file(file);
        }
        !named
    });
    Ok(owed)
}

/// Gives back the shares a tenant's saves left owed: a save whose process
/// died before its manifest landed, or whose shards were not there to
/// take them back. A manifest that names one keeps it.
async fn settle_owed(tenant_root: &Path) {
    let root = tenant_root.to_path_buf();
    let owed = blocking(move || owed_shares(&root)).await;
    let owed = match owed {
        Ok(owed) => owed,
        Err(error) => {
            tracing::warn!(?error, "snapshots: shares owed to the shards stay owed");
            return;
        }
    };
    for (file, id) in owed {
        match scheduler::drop_slots(0, space(tenant_root), id).await {
            Ok(_) => {
                let _ = std::fs::remove_file(file);
            }
            Err(error) => {
                tracing::warn!(%error, "snapshots: a share owed to the shards stays owed");
            }
        }
    }
}

fn store_domain(stores: &store_registry::Stores) -> Hash256 {
    store_registry::with_kv_lock(&stores.kv, "snapshot-domain", |kv| kv.domain())
}

/// Removes each of `names` under `shared` that no snapshot links, with what a
/// write of it cut short left.
fn unlink_unread(shared: &Path, names: &[String]) -> std::io::Result<()> {
    for name in names {
        for path in [shared.join(name), shared.join(format!("part-{name}"))] {
            match std::fs::metadata(&path) {
                Ok(meta) if links::count(&path, &meta)? == 1 => std::fs::remove_file(&path)?,
                Ok(_) => {}
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => return Err(error),
            }
        }
    }
    Ok(())
}

/// Each page into `tmp`, linked from `shared` where a page of the same bytes
/// is there already: the file names, and the bytes written. A sealed page's
/// key says so without reading it; one a decode wrote has none, so its bytes
/// are read and hashed. What it puts down under `shared` is named in
/// `created` as it goes, so a save that fails can take it back. A run that
/// would pass `budget`, what the pages may take, is refused before it is
/// written.
#[allow(clippy::too_many_arguments, reason = "one snapshot's parts")]
async fn write_pages(
    engine: usize,
    stores: &store_registry::Stores,
    set: &ExportedSet,
    tmp: &Path,
    shared: &Path,
    budget: u64,
    root: &Path,
    created: &mut Vec<String>,
) -> Result<(Vec<String>, u64), HandleError> {
    let mut files = vec![String::new(); set.pages.len()];
    // Every page is read and named by its bytes: a key names the tokens a
    // page holds, not the bytes a run of another fire's width wrote for them.
    let wanted: Vec<usize> = (0..set.pages.len()).collect();
    let have = {
        let root = root.to_path_buf();
        blocking(move || used(&root)).await?
    };
    let refuse = |total: u64| over_budget(total - budget);
    if have > budget {
        return Err(refuse(have));
    }
    let mut written = 0;
    for run in wanted.chunks(CHUNK_PAGES) {
        let backings: Vec<_> = run.iter().map(|&at| set.pages[at].backing).collect();
        let bytes = read_pages(engine, stores, &backings).await?;
        let each = bytes.len() / run.len();
        let named: Vec<(usize, String, Vec<u8>)> = run
            .iter()
            .zip(bytes.chunks(each))
            .map(|(&at, page)| {
                (
                    at,
                    format!("c{}", hex(blake3::hash(page).as_bytes())),
                    page.to_vec(),
                )
            })
            .collect();
        for (at, name, _) in &named {
            files[*at] = name.clone();
        }
        let shared = shared.to_path_buf();
        let fresh: Vec<(usize, String, Vec<u8>)> = {
            let shared = shared.clone();
            blocking(move || {
                let mut seen = HashSet::new();
                Ok(named
                    .into_iter()
                    .filter(|(_, name, _)| seen.insert(name.clone()) && !shared.join(name).exists())
                    .collect())
            })
            .await?
        };
        let adding: u64 = fresh.iter().map(|(_, _, bytes)| bytes.len() as u64).sum();
        if have + written + adding > budget {
            return Err(refuse(have + written + adding));
        }
        created.extend(fresh.iter().map(|(_, name, _)| name.clone()));
        written += blocking(move || {
            let fresh: Vec<_> = fresh.iter().collect();
            // A sync is the cost of a save: they run side by side.
            let each = fresh.len().div_ceil(SYNCS).max(1);
            std::thread::scope(|scope| {
                let threads: Vec<_> = fresh
                    .chunks(each)
                    .map(|pages| scope.spawn(|| write_shared(&shared, pages)))
                    .collect();
                threads
                    .into_iter()
                    .try_for_each(|thread| thread.join().expect("a page's write panicked"))
            })?;
            Ok(fresh
                .iter()
                .map(|(_, _, bytes)| bytes.len() as u64)
                .sum::<u64>())
        })
        .await?;
    }
    let (tmp, shared, names) = (tmp.join(KV), shared.to_path_buf(), files.clone());
    blocking(move || {
        for (at, name) in names.iter().enumerate() {
            std::fs::hard_link(shared.join(name), tmp.join(at.to_string()))?;
        }
        Ok(())
    })
    .await?;
    Ok((files, written))
}

fn write_shared(shared: &Path, pages: &[&(usize, String, Vec<u8>)]) -> std::io::Result<()> {
    for (_, name, bytes) in pages {
        let part = shared.join(format!("part-{name}"));
        let mut file = std::fs::File::create(&part)?;
        file.write_all(bytes)?;
        file.sync_data()?;
        std::fs::rename(part, shared.join(name))?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments, reason = "one snapshot's parts")]
async fn finish(
    kv: &KvWorkingSet,
    stores: &store_registry::Stores,
    cursor: &Cursor,
    name: &str,
    set: ExportedSet,
    state: Option<(SavedState, Vec<u8>)>,
    spent: Spent,
    shards: Option<SavedShards>,
    tmp: PathBuf,
    dir: PathBuf,
) -> Result<Value, HandleError> {
    let (state, state_bytes) = match state {
        Some((saved, bytes)) => (Some(saved), bytes),
        None => (None, Vec::new()),
    };
    let tokens = cursor.tail.map_or(set.folded, u64::from);
    let bytes = spent.bytes + state_bytes.len() as u64;
    let manifest = Manifest {
        version: VERSION,
        name: name.to_string(),
        domain: hex(&store_domain(stores)),
        page_tokens: kv.page_size,
        tokens,
        bytes,
        cursor: SavedCursor {
            tail: cursor.tail,
            reserved: cursor.reserved,
            written: cursor.written_end(),
            readable: cursor.readable(),
            spans: cursor.spans.clone(),
        },
        page_len: set.page_len,
        folded: set.folded,
        prompt_pages: set.prompt_pages,
        logged: set.logged.clone(),
        pages: set
            .pages
            .iter()
            .map(|page| page.key.as_ref().map(|key| hex(key)))
            .collect(),
        files: spent.files,
        state,
        shards,
    };
    let text = serde_json::to_vec(&manifest).map_err(|error| failed("the manifest", error))?;
    let hashes = token_bytes(&set.pages);
    blocking(move || {
        std::fs::write(tmp.join(STATE), state_bytes)?;
        std::fs::write(tmp.join(TOKENS), hashes)?;
        std::fs::write(tmp.join(MANIFEST), text)?;
        sync_disk(&tmp)?;
        std::fs::rename(&tmp, &dir)
    })
    .await?;
    Ok(json!({ "ok": true, "tokens": tokens, "bytes": bytes }))
}

/// What is written before the rename stands past a crash of the host, not
/// only of this process.
fn sync_disk(dir: &Path) -> std::io::Result<()> {
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        if entry.file_type()?.is_dir() {
            sync_dir(&entry.path())?;
            continue;
        }
        // Flushing a file asks for write access on Windows; unix takes either.
        std::fs::OpenOptions::new()
            .write(true)
            .open(entry.path())?
            .sync_all()?;
    }
    sync_dir(dir)
}

/// A directory's entries, synced: unix syncs the directory itself; Windows
/// opens no directory as a file, and its file system journals the entries.
#[cfg(unix)]
fn sync_dir(dir: &Path) -> std::io::Result<()> {
    std::fs::File::open(dir)?.sync_all()
}

#[cfg(not(unix))]
fn sync_dir(_dir: &Path) -> std::io::Result<()> {
    Ok(())
}

/// A working set as `name` stands, off the device: the next process to bind
/// it brings it back as it would an evicted one.
pub(super) async fn load(holder: ProcessId, tenant: &str, name: &str) -> Result<Held, HandleError> {
    let dir = dir_of(&store()?.0, tenant, name)?;
    let _busy = BUSY.lock().await;
    let engine = 0;
    let stores = store_registry::get(0, engine);
    if !dir.exists() {
        return Err(no_snapshot(name));
    }
    let d = dir.clone();
    let manifest: Manifest = blocking(move || {
        serde_json::from_slice(&std::fs::read(d.join(MANIFEST))?).map_err(std::io::Error::other)
    })
    .await?;
    if manifest.version != VERSION {
        return Err(HandleError::invalid(format!(
            "snapshot `{name}` is of version {}",
            manifest.version
        )));
    }
    if manifest.domain != hex(&store_domain(&stores)) || manifest.page_tokens != stores.kv_page_size
    {
        return Err(HandleError::invalid(format!(
            "snapshot `{name}` was kept by another model or layout"
        )));
    }
    if manifest.shards.is_some() {
        let held = load_on_shards(holder, tenant, &dir, &stores, manifest).await?;
        touch(&dir).await;
        return Ok(held);
    }
    let count = manifest.pages.len();
    let tier = tier_list(&stores);
    let slots = alloc_slots(&stores, count)?;
    let filled = async {
        for run in (0..count).collect::<Vec<_>>().chunks(CHUNK_PAGES) {
            let files: Vec<PathBuf> = run
                .iter()
                .map(|at| dir.join(KV).join(at.to_string()))
                .collect();
            let bytes = blocking(move || {
                let mut all = Vec::new();
                for file in files {
                    all.extend(std::fs::read(file)?);
                }
                Ok(all)
            })
            .await?;
            let ids: Vec<u32> = run.iter().map(|&at| slots[at]).collect();
            match tier {
                // A shared pool's host slots are host tier slots.
                Some(list) => scheduler::write_tier_slots(engine, vec![(list, ids)], bytes).await,
                None => scheduler::write_host_kv(engine, ids, bytes).await,
            }
            .map_err(|error| failed("writing pages to the host", error))?;
        }
        Ok::<_, HandleError>(())
    }
    .await;
    if let Err(error) = filled {
        free_slots(&stores, slots);
        return Err(error);
    }
    let (d, n) = (dir.clone(), count);
    let (hashes, state_bytes) = match blocking(move || {
        let hashes = std::fs::read(d.join(TOKENS))?;
        let hashes = token_hashes(&hashes, n)
            .ok_or_else(|| std::io::Error::other("its token hashes are cut short"))?;
        Ok((hashes, std::fs::read(d.join(STATE))?))
    })
    .await
    {
        Ok(read) => read,
        Err(error) => {
            free_slots(&stores, slots);
            return Err(error);
        }
    };
    let rs = match &manifest.state {
        Some(saved) => match load_state(engine, saved, &state_bytes).await {
            Ok(rs) => Some(rs),
            Err(error) => {
                free_slots(&stores, slots);
                return Err(error);
            }
        },
        None => None,
    };
    let Manifest {
        pages,
        cursor,
        page_len,
        folded,
        prompt_pages,
        logged,
        ..
    } = manifest;
    let exported = ExportedSet {
        pages: pages
            .into_iter()
            .zip(hashes)
            .map(|(key, token_hashes)| ExportedPage {
                backing: KvPageBacking::Swapped(HostKvSlotId(0)),
                key: key.as_deref().and_then(unhash),
                token_hashes,
            })
            .collect(),
        page_len,
        folded,
        prompt_pages,
        logged,
    };
    let backings = slots
        .into_iter()
        .map(|slot| KvPageBacking::Swapped(HostKvSlotId(slot)))
        .collect();
    let id = store_registry::with_kv_lock(&stores.kv, "snapshot-load", |kv| {
        kv.import(exported, backings, tenant, holder)
    })
    .map_err(|error| failed("taking the pages in", error))?;
    let kv = KvWorkingSet::new(0, engine, id, stores.kv_page_size);
    touch(&dir).await;
    Ok(Held::park(holder, kv, rs, restored(cursor)))
}

fn restored(cursor: SavedCursor) -> Cursor {
    Cursor {
        tail: cursor.tail,
        reserved: cursor.reserved,
        written: cursor.written,
        readable: cursor.readable,
        untold: false,
        staged: Vec::new(),
        spans: cursor.spans,
        ..Cursor::default()
    }
}

/// The geometry a kept state is of, once it is this model's.
fn state_geometry(saved: &SavedState) -> Result<RsGeometry, HandleError> {
    let geom = RsGeometry {
        state_size: saved.state_size,
        buffer_page_tokens: saved.buffer_page_tokens,
    };
    let caps = crate::model::model().rs_caps();
    if !caps.has_state()
        || caps.state_size != geom.state_size
        || caps.buffer_page_size != geom.buffer_page_tokens
        || caps.window_state != saved.window_state
    {
        return Err(HandleError::invalid(
            "its recurrent state is not this model's",
        ));
    }
    Ok(geom)
}

/// [`load`] of a snapshot its shards keep: device pages and a record taken
/// fresh, each shard writes its share into them, and the set comes back as
/// it was saved, on the device.
async fn load_on_shards(
    holder: ProcessId,
    tenant: &str,
    dir: &Path,
    stores: &store_registry::Stores,
    manifest: Manifest,
) -> Result<Held, HandleError> {
    let engine = 0;
    let shares = manifest
        .shards
        .as_ref()
        .expect("a snapshot its shards keep");
    let digests = shares
        .digests
        .iter()
        .map(|digest| unhash(digest))
        .collect::<Option<Vec<[u8; 32]>>>()
        .ok_or_else(|| HandleError::invalid("its shards' digests are not digests"))?;
    let count = manifest.pages.len();
    let geom = manifest.state.as_ref().map(state_geometry).transpose()?;
    let d = dir.to_path_buf();
    let hashes = blocking(move || {
        let hashes = std::fs::read(d.join(TOKENS))?;
        token_hashes(&hashes, count)
            .ok_or_else(|| std::io::Error::other("its token hashes are cut short"))
    })
    .await;
    let resident_keys = manifest.state.as_ref().and_then(|saved| {
        let hashes = hashes.as_ref().ok()?;
        let end = manifest.folded;
        if !saved.folded
            || u64::from(saved.frozen) != end
            || manifest.tokens != end
            || manifest.page_len != count as u64
            || manifest.prompt_pages != manifest.page_len
            || manifest.logged.len() as u64 != end
            || manifest.page_len * u64::from(manifest.page_tokens) != end
        {
            return None;
        }
        let keys = store_registry::with_kv_lock(&stores.kv, "snapshot-keys", |kv| {
            kv.snapshot_keys(tenant, holder, &manifest.logged)
        });
        hashes
            .iter()
            .map(|page| crate::store::kv::hash::page_hash(page))
            .eq(keys.iter().copied())
            .then_some(keys)
    });
    let resident = async {
        let keys = resident_keys.as_ref()?;
        let key = keys.last()?;
        let (geom, saved) = geom.zip(manifest.state.as_ref())?;
        let (id, adopted, state) = {
            let mut store = stores.rs.lock().unwrap();
            let id = store.create_working_set(geom);
            (
                id,
                store.adopt_checkpoint_checked(id, key),
                store.export(id),
            )
        };
        let rs = RsWorkingSet::new(0, engine, id, geom);
        let (true, mut pins) = adopted.ok()? else {
            return None;
        };
        if saved_state(&rs, &state.ok()?, saved.bytes) != *saved {
            return None;
        }
        let (id, kv_pins) = store_registry::with_kv_lock(&stores.kv, "snapshot-resident", |kv| {
            kv.attach_snapshot(keys, &manifest.logged)
        })?;
        let kv = KvWorkingSet::new(0, engine, id, stores.kv_page_size);
        pins.extend(kv_pins);
        if !pins.is_empty() {
            scheduler::pin_vm(engine, pins).await.ok()?;
        }
        store_registry::with_kv_lock(&stores.kv, "snapshot-resident", |kv| {
            kv.share_snapshot(id, tenant, holder);
        });
        Some((kv, rs))
    };
    if let Some((kv, rs)) = resident.await {
        tracing::debug!(tokens = manifest.tokens, "snapshot: reused resident prefix");
        return Ok(Held::park(holder, kv, Some(rs), restored(manifest.cursor)));
    }
    let rs = manifest
        .state
        .as_ref()
        .map_or(RsUnits::default(), |saved| RsUnits {
            slots: u32::from(saved.folded),
            pages: saved
                .buffer
                .iter()
                .chain(&saved.window_buffer)
                .filter(|&&page| page)
                .count() as u32,
            wbuf: saved.window_buffer.iter().filter(|&&page| page).count() as u32,
        });
    let kv_pages =
        u32::try_from(count).map_err(|_| HandleError::invalid("too many snapshot pages"))?;
    let planner = planner::planner_for(0, engine)
        .ok_or_else(|| HandleError::invalid("no device planner for the snapshot"))?;
    let mut grant = planner
        .acquire_snapshot(holder, Demand { kv_pages, rs })
        .await
        .ok_or_else(|| {
            HandleError::quota(format!(
                "the device has no room for {count} kv pages and recurrent state ({rs})"
            ))
        })?;
    let give_pages = |pages: Vec<_>| {
        store_registry::with_kv_lock(&stores.kv, "snapshot-load", |kv| {
            kv.release_device_reservation(pages)
        });
    };
    let Some(lids) =
        store_registry::with_kv_lock(&stores.kv, "snapshot-vm", |kv| kv.vm_lids(grant.lend_kv()))
    else {
        return Err(HandleError::invalid(
            "a snapshot its shards keep, loaded where the shards do not keep memory",
        ));
    };
    let mut units = vec![(::engine::wire::PageKind::Kv, lids)];
    let state = match &manifest.state {
        Some(saved) => {
            let store = stores.rs.lock().unwrap();
            let set = state_set(saved, grant.lend_rs());
            match store.vm_units(&set) {
                Some(more) => units.extend(more),
                None => {
                    return Err(HandleError::invalid(
                        "a recurrent state the shards do not name",
                    ));
                }
            }
            Some((std::mem::take(grant.lend_rs()), set))
        }
        None => None,
    };
    let pages = std::mem::take(grant.lend_kv());
    let shards = space(&tenant_dir(&store()?.0, tenant));
    let written = match hashes {
        Ok(hashes) => scheduler::load_slots(engine, shards, shares.id.clone(), units, digests)
            .await
            .map(|()| hashes)
            .map_err(|error| failed("writing the snapshot from its shards", error)),
        Err(error) => Err(error),
    };
    let hashes = match written {
        Ok(hashes) => hashes,
        Err(error) => {
            if let Some((grant, _)) = state {
                stores.rs.lock().unwrap().release_reservation(grant);
            }
            give_pages(pages);
            return Err(error);
        }
    };
    let rs = state.map(|(_, set)| {
        let geom = geom.expect("a state's geometry, checked above");
        let id = stores.rs.lock().unwrap().import(geom, set);
        RsWorkingSet::new(0, engine, id, geom)
    });
    let Manifest {
        pages: keys,
        cursor,
        page_len,
        folded,
        prompt_pages,
        logged,
        ..
    } = manifest;
    let exported = ExportedSet {
        pages: keys
            .into_iter()
            .zip(hashes)
            .map(|(key, token_hashes)| ExportedPage {
                backing: KvPageBacking::Resident(crate::store::kv::page_table::PhysicalKvPageId(0)),
                key: key.as_deref().and_then(unhash),
                token_hashes,
            })
            .collect(),
        page_len,
        folded,
        prompt_pages,
        logged,
    };
    let backings = pages.into_iter().map(KvPageBacking::Resident).collect();
    let id = store_registry::with_kv_lock(&stores.kv, "snapshot-load", |kv| {
        kv.import(exported, backings, tenant, holder)
    })
    .map_err(|error| failed("taking the pages in", error))?;
    if let (Some(key), Some(rs)) = (resident_keys.as_ref().and_then(|keys| keys.last()), &rs) {
        let mut store = stores.rs.lock().unwrap();
        if !store.has_checkpoint(key) && store.checkpoint_room() {
            let _ = store.checkpoint(rs.id, *key, Some(holder));
        }
    }
    let kv = KvWorkingSet::new(0, engine, id, stores.kv_page_size);
    Ok(Held::park(holder, kv, rs, restored(cursor)))
}

/// A kept state's set on the device slots `grant` gave, table for table.
fn state_set(saved: &SavedState, grant: &crate::store::rs::RsGrant) -> RsExport {
    let mut pages = grant.pages.iter().copied();
    let mut wpages = grant.wpages.iter().copied();
    let buffer = saved
        .buffer
        .iter()
        .map(|&page| page.then(|| pages.next().expect("granted above")))
        .collect();
    // A store of windowed layers alone keeps its window buffer as its pages.
    let wbuffer = saved
        .window_buffer
        .iter()
        .map(|&page| {
            page.then(|| {
                wpages
                    .next()
                    .or_else(|| pages.next())
                    .expect("granted above")
            })
        })
        .collect();
    RsExport {
        folded: saved.folded.then(|| grant.slots[0]),
        buffer,
        base: saved.base,
        frozen: saved.frozen,
        wbuffer,
        wbase: saved.window_base,
    }
}

async fn load_state(
    engine: usize,
    saved: &SavedState,
    bytes: &[u8],
) -> Result<RsWorkingSet, HandleError> {
    let stores = store_registry::get(0, engine);
    let geom = state_geometry(saved)?;
    let slots = usize::from(saved.folded);
    let pages = saved.buffer.iter().filter(|&&page| page).count();
    let wpages = saved.window_buffer.iter().filter(|&&page| page).count();
    let rows = {
        let mut store = stores.rs.lock().unwrap();
        store
            .take_host_of(slots, pages, wpages)
            .ok_or_else(|| HandleError::quota("the host has no room for this recurrent state"))?
    };
    let tier = {
        let store = stores.rs.lock().unwrap();
        store.is_shared().then(|| store.tier_refs(&rows))
    };
    let written = match tier {
        // A shared pool's host rows are host tier slots (CONTRACT-BC 22).
        Some(refs) => scheduler::write_tier_slots(engine, refs, bytes.to_vec()).await,
        None => Err(anyhow::anyhow!(
            "a state outside a shared pool is not saved to the host"
        )),
    };
    let mut store = stores.rs.lock().unwrap();
    if let Err(error) = written {
        store.give_host(rows);
        return Err(failed("writing recurrent state to the host", error));
    }
    let mut buffered = rows[slots..].iter().copied();
    let table: Vec<Option<RsSlotId>> = saved
        .buffer
        .iter()
        .map(|&page| page.then(|| buffered.next().expect("counted above")))
        .collect();
    let wbuffer: Vec<Option<RsSlotId>> = saved
        .window_buffer
        .iter()
        .map(|&page| page.then(|| buffered.next().expect("counted above")))
        .collect();
    let set = RsExport {
        folded: saved.folded.then(|| rows[0]),
        buffer: table,
        base: saved.base,
        frozen: saved.frozen,
        wbuffer,
        wbase: saved.window_base,
    };
    let id = store.import(geom, set);
    Ok(RsWorkingSet::new(0, engine, id, geom))
}

/// Gives back a name; what its pages share with others stays.
pub(super) async fn delete(tenant: &str, name: &str) -> Result<Value, HandleError> {
    let store = store()?.0;
    let dir = dir_of(&store, tenant, name)?;
    let root = tenant_dir(&store, tenant);
    let _busy = BUSY.lock().await;
    settle_owed(&root).await;
    if !dir.exists() {
        return Err(no_snapshot(name));
    }
    let d = dir.clone();
    let manifest = blocking(move || Ok(maintenance::read_manifest(&d).ok())).await?;
    let shard_space = space(&root);
    let owed = blocking(move || maintenance::delete(&root, &dir, manifest.as_ref())).await?;
    if let Some((id, owed)) = owed {
        scheduler::drop_slots(0, shard_space, id)
            .await
            .map_err(|error| failed("the snapshot name was removed; shares remain owed", error))?;
        let _ = std::fs::remove_file(owed);
    }
    Ok(json!({ "ok": true }))
}

pub(super) async fn list(tenant: &str, prefix: &str) -> Result<Value, HandleError> {
    let root = tenant_dir(&store()?.0, tenant);
    let prefix = prefix.to_string();
    let snapshots = blocking(move || maintenance::list(&root, &prefix)).await?;
    Ok(json!({ "snapshots": snapshots }))
}

#[cfg(test)]
mod offline_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_crash_leaves_nothing_a_restart_keeps() {
        let root = std::env::temp_dir().join(format!("pie-snapshots-{}", Uuid::new_v4()));
        let tenant = root.join("t00");
        let pages = tenant.join(SHARED).join("domain");
        std::fs::create_dir_all(tenant.join("tmp-1").join(KV)).unwrap();
        std::fs::create_dir_all(tenant.join("s00").join(KV)).unwrap();
        std::fs::create_dir_all(&pages).unwrap();
        std::fs::write(pages.join("linked"), b"a").unwrap();
        std::fs::write(pages.join("orphan"), b"b").unwrap();
        std::fs::write(pages.join("part-x"), b"c").unwrap();
        std::fs::hard_link(pages.join("linked"), tenant.join("s00").join(KV).join("0")).unwrap();

        sweep(&root).unwrap();

        assert!(!tenant.join("tmp-1").exists());
        assert!(pages.join("linked").exists(), "a snapshot reads it");
        assert!(!pages.join("orphan").exists());
        assert!(!pages.join("part-x").exists());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_first_shard_save_records_what_it_owes() -> anyhow::Result<()> {
        let temp = tempfile::tempdir()?;
        let tenant = temp.path().join("t00");
        let owed = tenant.join(format!("{OWED}first"));
        assert!(!tenant.exists());
        record_owed(&owed)?;
        assert_eq!(owed_shares(&tenant)?, vec![(owed, "first".into())]);
        Ok(())
    }

    #[test]
    fn a_share_a_manifest_names_is_owed_no_more() {
        let tenant = std::env::temp_dir().join(format!("pie-snapshots-{}", Uuid::new_v4()));
        let kept = tenant.join("s00");
        std::fs::create_dir_all(&kept).unwrap();
        let manifest = Manifest {
            version: VERSION,
            name: "a".into(),
            domain: String::new(),
            page_tokens: 16,
            tokens: 0,
            bytes: 0,
            cursor: SavedCursor {
                tail: None,
                reserved: 0,
                written: 0,
                readable: 0,
                spans: Vec::new(),
            },
            page_len: 0,
            folded: 0,
            prompt_pages: 0,
            logged: Vec::new(),
            pages: Vec::new(),
            files: Vec::new(),
            state: None,
            shards: Some(SavedShards {
                id: "landed".into(),
                digests: Vec::new(),
            }),
        };
        std::fs::write(kept.join(MANIFEST), serde_json::to_vec(&manifest).unwrap()).unwrap();
        std::fs::write(tenant.join(format!("{OWED}landed")), b"").unwrap();
        std::fs::write(tenant.join(format!("{OWED}cut")), b"").unwrap();

        let owed = owed_shares(&tenant).unwrap();

        assert_eq!(
            owed,
            vec![(tenant.join(format!("{OWED}cut")), "cut".to_string())]
        );
        assert!(!tenant.join(format!("{OWED}landed")).exists());
        std::fs::remove_dir_all(tenant).unwrap();
    }

    #[test]
    fn a_failed_save_takes_back_only_what_nothing_links() {
        let root = std::env::temp_dir().join(format!("pie-snapshots-{}", Uuid::new_v4()));
        let shared = root.join(SHARED).join("domain");
        let kept = root.join("s00").join(KV);
        std::fs::create_dir_all(&shared).unwrap();
        std::fs::create_dir_all(&kept).unwrap();
        std::fs::write(shared.join("mine"), b"a").unwrap();
        std::fs::write(shared.join("part-cut"), b"b").unwrap();
        std::fs::write(shared.join("theirs"), b"c").unwrap();
        std::fs::hard_link(shared.join("theirs"), kept.join("0")).unwrap();
        std::fs::write(shared.join("unnamed"), b"d").unwrap();

        let names = ["mine", "cut", "theirs", "never"].map(String::from);
        unlink_unread(&shared, &names).unwrap();

        assert!(!shared.join("mine").exists());
        assert!(!shared.join("part-cut").exists(), "a write cut short");
        assert!(shared.join("theirs").exists(), "a snapshot links it");
        assert!(shared.join("unnamed").exists(), "not this save's");
        std::fs::remove_dir_all(root).unwrap();
    }

    /// What a save keeps states the frozen length: it waits for a fold the
    /// device counts, and one that failed refuses it by name, before any
    /// byte of the record is read.
    #[tokio::test(flavor = "current_thread")]
    async fn a_save_waits_for_a_fold_the_device_counts_and_is_refused_by_its_failure() {
        use futures::FutureExt;

        use crate::handle::held::tests::{DEVICE_LOST, folding};
        configure(
            std::env::temp_dir().join(format!("pie-snapshots-{}", Uuid::new_v4())),
            u64::MAX,
        )
        .unwrap();
        let (held, stores, rs) = folding();
        let mut saving = Box::pin(save(&held, "tenant", "kept"));
        assert!(
            saving.as_mut().now_or_never().is_none(),
            "the frozen length is behind the record until the fold settles"
        );
        stores
            .rs
            .lock()
            .unwrap()
            .end_device_fold(rs, None, Some(DEVICE_LOST));
        let refused = saving.await.expect_err("its length is not known");
        assert!(
            refused.message.contains("reading recurrent state")
                && refused.message.contains(DEVICE_LOST),
            "{}",
            refused.message
        );
    }

    /// What a save keeps states the cursor's frozen length, and a load
    /// takes it as exact: a set whose length a fold left unknown is refused
    /// by name, before any byte of it is read.
    #[tokio::test(flavor = "current_thread")]
    async fn a_save_of_a_set_whose_frozen_length_is_not_known_is_refused_by_name() {
        use crate::handle::held::tests::unplaced;
        configure(
            std::env::temp_dir().join(format!("pie-snapshots-{}", Uuid::new_v4())),
            u64::MAX,
        )
        .unwrap();
        let held = unplaced();
        let refused = save(&held, "tenant", "bound").await;
        let refused = refused.expect_err("a bound is not kept");
        assert!(
            refused.message.contains("reading the frozen length")
                && refused
                    .message
                    .contains(crate::store::kv::page_table::UNPLACED),
            "{}",
            refused.message
        );
    }

    #[test]
    fn token_hashes_read_back_as_they_were_written() {
        let page = |token_hashes| ExportedPage {
            backing: KvPageBacking::Swapped(HostKvSlotId(0)),
            key: None,
            token_hashes,
        };
        let pages = [page(vec![Some([7; 32]), None]), page(Vec::new())];
        let bytes = token_bytes(&pages);
        let back = token_hashes(&bytes, 2).unwrap();
        assert_eq!(back[0], [Some([7; 32]), None]);
        assert!(back[1].is_empty());
        assert!(token_hashes(&bytes[..bytes.len() - 5], 2).is_none());
    }
}
