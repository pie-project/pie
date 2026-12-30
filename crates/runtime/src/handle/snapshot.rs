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
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use uuid::Uuid;

use super::HandleError;
use super::held::{Held, Parts};
use crate::inferlet::ProcessId;
use crate::inferlet::host::working_set::Cursor;
use crate::model::RsCaps;
use crate::planner::{self, Demand};
use crate::scheduler;
use crate::store::kv::hash::Hash256;
use crate::store::kv::page_table::{ExportedPage, ExportedSet, KvPageBacking};
use crate::store::kv::working_set::KvWorkingSet;
use crate::store::registry as store_registry;
use crate::store::rs::working_set::RsWorkingSet;
use crate::store::rs::{RsExport, RsGeometry, RsUnits};

pub(crate) mod maintenance;

const VERSION: u32 = 3;
/// Names are file names here, written out in hex.
pub(crate) const MAX_NAME_BYTES: usize = 100;
const MANIFEST: &str = "manifest.json";
const TOKENS: &str = "token-hashes.bin";
const STATE: &str = "state.bin";
const KV: &str = "kv";
/// A tenant's record of shares a save put on its shards and has not given
/// back, one empty file a save (`owed-<id>`): written before the shards
/// keep anything, removed once a manifest names the shares or the shards
/// gave them back.
const OWED: &str = "owed-";

static STORE: crate::slot::Slot<(PathBuf, u64)> = crate::slot::Slot::new();
/// One save, load or delete at a time: a page's link count is what says
/// whether it is still read.
static BUSY: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

pub(crate) fn configure(dir: PathBuf, budget: u64) {
    if let Err(error) = sweep(&dir) {
        tracing::warn!(%error, "snapshots: leftovers of a crash stay on disk");
    }
    let _ = STORE.set((dir, budget));
}

/// The next boot states its own store, or none.
pub(crate) fn reset() {
    STORE.clear();
}

/// What a crash left: saves that never landed and deletes that never
/// finished.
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
    }
    Ok(())
}

fn store() -> Result<(PathBuf, u64), HandleError> {
    STORE
        .get()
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
    logged: crate::store::kv::hash::Rows,
    /// What the adapter its rows were computed with is, by content.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    adapter: Option<String>,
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

#[derive(Serialize, Deserialize)]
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
    /// How the rings are cut into the record's pieces
    /// ([`crate::model::RsCaps::ring_cut`]): a record of another cut has the
    /// same bytes and holds its rows elsewhere.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    ring_cut: Option<u32>,
    /// The group of a clip's frames the record holds
    /// ([`poem_ir::LaneClass::frames`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    frames: Option<u32>,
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

/// A file's identity on its volume.
#[cfg(unix)]
fn file_id(_: &Path, meta: &std::fs::Metadata) -> std::io::Result<u64> {
    use std::os::unix::fs::MetadataExt;
    Ok(meta.ino())
}

#[cfg(windows)]
fn file_id(path: &Path, _: &std::fs::Metadata) -> std::io::Result<u64> {
    let info = winapi_util::file::information(std::fs::File::open(path)?)?;
    Ok(info.file_index())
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
            } else if seen.insert(file_id(&entry.path(), &meta)?) {
                bytes += meta.len();
            }
        }
    }
    Ok(bytes)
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
    let Parts { kv, .. } = held.parts();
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
    let _pinned = Pinned {
        stores: stores.clone(),
        pin: Some(pin),
    };
    let lids = vm_lids(&stores, &set)
        .ok_or_else(|| HandleError::quota("some of this set's pages are not on the device"))?;
    save_on_shards(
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
    .await
}

/// The pages a save reads, held until it is done with them or its caller is
/// gone.
struct Pinned {
    stores: store_registry::Stores,
    pin: Option<crate::store::kv::ReaderPin>,
}

impl Drop for Pinned {
    fn drop(&mut self) {
        if let Some(pin) = self.pin.take() {
            store_registry::with_kv_lock(&self.stores.kv, "snapshot-pin", |kv| {
                kv.release_reader(pin);
            });
        }
    }
}

/// The shards' logical ids of `set`'s pages, where every page is on the
/// device.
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

/// The state a set's record and buffers stand for, its bytes kept by the
/// shards.
fn saved_state(rs: &RsWorkingSet, set: &RsExport) -> SavedState {
    SavedState {
        state_size: rs.geom.state_size,
        buffer_page_tokens: rs.geom.buffer_page_tokens,
        folded: set.folded.is_some(),
        buffer: set.buffer.iter().map(Option::is_some).collect(),
        base: set.base,
        frozen: set.frozen,
        bytes: 0,
        window_state: crate::model::model().rs_caps().window_state,
        ring_cut: crate::model::model().rs_caps().ring_cut,
        frames: set.frames,
        window_buffer: set.wbuffer.iter().map(Option::is_some).collect(),
        window_base: set.wbase,
    }
}

/// The rest of [`save`]: each shard keeps its share of the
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
    let tmp = tenant_root.join(format!("tmp-{}", Uuid::new_v4()));
    let t = tmp.clone();
    blocking(move || std::fs::create_dir_all(t.join(KV))).await?;
    let finished = finish(
        kv,
        stores,
        cursor,
        name,
        set,
        state.map(|(rs, set)| saved_state(rs, &set)),
        // What this save put down: a unit another snapshot keeps costs
        // nothing again.
        fresh,
        SavedShards {
            id: id.clone(),
            digests: saved.iter().map(|(digest, ..)| hex(digest)).collect(),
        },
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

#[allow(clippy::too_many_arguments, reason = "one snapshot's parts")]
async fn finish(
    kv: &KvWorkingSet,
    stores: &store_registry::Stores,
    cursor: &Cursor,
    name: &str,
    set: ExportedSet,
    state: Option<SavedState>,
    bytes: u64,
    shards: SavedShards,
    tmp: PathBuf,
    dir: PathBuf,
) -> Result<Value, HandleError> {
    let tokens = cursor.tail.map_or(set.folded, u64::from);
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
        adapter: kv.adapter.and_then(identity).map(|adapter| hex(&adapter)),
        pages: set
            .pages
            .iter()
            .map(|page| page.key.as_ref().map(|key| hex(key)))
            .collect(),
        files: Vec::new(),
        state,
        shards: Some(shards),
    };
    let text = serde_json::to_vec(&manifest).map_err(|error| failed("the manifest", error))?;
    let hashes = token_bytes(&set.pages);
    blocking(move || {
        std::fs::write(tmp.join(STATE), [])?;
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

/// A working set as `name` stands.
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
    let adapter = served_adapter(name, &manifest)?;
    if manifest.shards.is_none() {
        return Err(HandleError::invalid(format!(
            "snapshot `{name}` was kept by an older build, its bytes by no shard"
        )));
    }
    let held = load_on_shards(holder, tenant, &dir, &stores, manifest, adapter).await?;
    touch(&dir).await;
    Ok(held)
}

/// What the served adapter `id` is.
fn identity(id: u32) -> Option<[u8; 32]> {
    let served = artifact::adapters::served();
    Some(served.get(id as usize)?.fitted.identity)
}

/// The served adapter the snapshot `name` was computed with, if with one: none
/// other goes on from its rows.
fn served_adapter(name: &str, manifest: &Manifest) -> Result<Option<u32>, HandleError> {
    let Some(adapter) = &manifest.adapter else {
        return Ok(None);
    };
    let served = artifact::adapters::served();
    let id = (served.iter()).position(|at| hex(&at.fitted.identity) == *adapter);
    id.map(|id| Some(id as u32)).ok_or_else(|| {
        HandleError::invalid(format!(
            "snapshot `{name}` was computed with an adapter that is not served"
        ))
    })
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

/// The geometry a kept state is of, once it is this model's, whose states
/// are `caps`.
fn state_geometry(saved: &SavedState, caps: RsCaps) -> Result<RsGeometry, HandleError> {
    let geom = RsGeometry {
        state_size: saved.state_size,
        buffer_page_tokens: saved.buffer_page_tokens,
    };
    if !caps.has_state()
        || caps.state_size != geom.state_size
        || caps.buffer_page_size != geom.buffer_page_tokens
        || caps.window_state != saved.window_state
        || caps.ring_cut != saved.ring_cut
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
    adapter: Option<u32>,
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
    let caps = crate::model::model().rs_caps();
    let geom = (manifest.state.as_ref())
        .map(|saved| state_geometry(saved, caps))
        .transpose()?;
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
    let mut load = planner
        .acquire_snapshot(ProcessId::new_v4(), Demand { kv_pages, rs })
        .await
        .ok_or_else(|| {
            HandleError::quota(format!(
                "the device has no room for {count} kv pages and recurrent state ({rs})"
            ))
        })?;
    let grant = &mut load.0;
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
            Some(set)
        }
        None => None,
    };
    let shards = space(&tenant_dir(&store()?.0, tenant));
    let (d, n) = (dir.to_path_buf(), count);
    let hashes = blocking(move || {
        let hashes = std::fs::read(d.join(TOKENS))?;
        token_hashes(&hashes, n)
            .ok_or_else(|| std::io::Error::other("its token hashes are cut short"))
    })
    .await?;
    let snapshot = shares.id.clone();
    // A queued shard write can outlive its caller.
    let mut load = crate::rt::spawn(async move {
        scheduler::load_slots(engine, shards, snapshot, units, digests)
            .await
            .map(|()| load)
    })
    .await
    .map_err(|error| failed("waiting for the snapshot load", error))?
    .map_err(|error| failed("writing the snapshot from its shards", error))?;
    let pages = std::mem::take(load.0.lend_kv());
    let rs = state.map(|set| {
        let geom = geom.expect("a state's geometry, checked above");
        let id = stores.rs.lock().unwrap().import(geom, set);
        *load.0.lend_rs() = Default::default();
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
        kv.import(
            exported,
            backings,
            tenant,
            holder,
            adapter.and_then(identity),
        )
    })
    .map_err(|error| failed("taking the pages in", error))?;
    let kv = KvWorkingSet::new(0, engine, id, stores.kv_page_size).adapted(adapter);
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
        frames: saved.frames,
    }
}

/// Gives back a name; what its shares have in common with others stays.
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
    let manifest = blocking(move || maintenance::read_manifest(&d)).await?;
    let shard_space = space(&root);
    let owed = blocking(move || maintenance::delete(&root, &dir, &manifest)).await?;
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
mod tests {
    use super::*;

    #[test]
    fn a_crash_leaves_nothing_a_restart_keeps() {
        let root = std::env::temp_dir().join(format!("pie-snapshots-{}", Uuid::new_v4()));
        let tenant = root.join("t00");
        std::fs::create_dir_all(tenant.join("tmp-1").join(KV)).unwrap();
        std::fs::create_dir_all(tenant.join("s00").join(KV)).unwrap();

        sweep(&root).unwrap();

        assert!(!tenant.join("tmp-1").exists());
        assert!(tenant.join("s00").exists(), "a name stays");
        std::fs::remove_dir_all(root).unwrap();
    }

    /// A record's rings cut otherwise take the same pieces and bytes: only
    /// the cut its state names tells them apart, and one that names none is
    /// not of a ring cut by choice.
    #[test]
    fn a_state_whose_rings_are_cut_otherwise_is_refused() {
        let caps = RsCaps {
            state_size: 4096,
            buffer_page_size: 16,
            window_state: true,
            folds_as_run: false,
            ring_cut: Some(15),
        };
        let kept = |cut: &str| -> SavedState {
            serde_json::from_str(&format!(
                r#"{{"state_size": 4096, "buffer_page_tokens": 16, "folded": true,
                    "buffer": [], "base": 0, "frozen": 0, "bytes": 0,
                    "window_state": true{cut}}}"#
            ))
            .unwrap()
        };
        assert!(state_geometry(&kept(r#", "ring_cut": 15"#), caps).is_ok());
        for other in [r#", "ring_cut": 9"#, ""] {
            assert!(state_geometry(&kept(other), caps).is_err(), "{other:?}");
        }
        let even = RsCaps {
            ring_cut: None,
            ..caps
        };
        assert!(state_geometry(&kept(""), even).is_ok());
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
            logged: crate::store::kv::hash::Rows::default(),
            adapter: None,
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
}
