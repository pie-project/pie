//! Snapshots: a working set kept on disk under a name, past its session and
//! its server.
//!
//! A snapshot is a directory, named for its tenant and its name, that appears
//! whole by a rename: its manifest, its recurrent state, and a file for each
//! kv page. Pages live once under `pages/`, by their content, and are hard
//! linked in, so turns of one conversation share what they share, and the disk
//! gives its space back with the last link.

use std::collections::HashSet;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use uuid::Uuid;

mod load;
mod transfer;
pub(super) use load::load;
use transfer::{alloc_slots, direct_domain, page_location, read_pages, read_state, tier_list};

use super::HandleError;
use super::held::{Held, Parts};
use crate::inferlet::ProcessId;
use crate::inferlet::host::working_set::Cursor;
use crate::scheduler::{self, TierKind, TierMove};
use crate::store::kv::hash::Hash256;
use crate::store::kv::page_table::{ExportedPage, ExportedSet, HostKvSlotId, KvPageBacking};
use crate::store::kv::working_set::KvWorkingSet;
use crate::store::registry as store_registry;
use crate::store::rs::working_set::RsWorkingSet;
use crate::store::rs::{RsExport, RsGeometry, RsSlotId, RsUnits};
use ::engine::MemoryDomain;

const VERSION: u32 = 2;
/// Names are file names here, written out in hex.
pub(crate) const MAX_NAME_BYTES: usize = 100;
/// Pages read or written at a time, directly without a host tier
/// and through host slots elsewhere.
const CHUNK_PAGES: usize = 64;
const DISK_THREADS: usize = 8;
const MANIFEST: &str = "manifest.json";
const TOKENS: &str = "token-hashes.bin";
const STATE: &str = "state.bin";
const KV: &str = "kv";
const SHARED: &str = "pages";

static STORE: crate::slot::Slot<(PathBuf, u64)> = crate::slot::Slot::new();
/// Serialize saves and deletes to preserve the shared pages' link counts.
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

/// What a crash left: saves that never landed, deletes that never finished,
/// and pages nothing links now.
fn sweep(root: &Path) -> std::io::Result<()> {
    let tenants = match std::fs::read_dir(root) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        other => other?,
    };
    for tenant in tenants {
        let tenant = tenant?.path();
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
    pub fn id(meta: &Metadata, _: impl FnOnce() -> io::Result<std::fs::File>) -> io::Result<u64> {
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
    pub fn id(_: &Metadata, file: impl FnOnce() -> io::Result<std::fs::File>) -> io::Result<u64> {
        Ok(winapi_util::file::information(file()?)?.file_index())
    }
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
    logged: Vec<u32>,
    /// Each page's key, where sealed.
    pages: Vec<Option<String>>,
    /// Each page's file under `pages/`, which holds what `kv/` links.
    files: Vec<String>,
    state: Option<SavedState>,
    state_hash: Option<String>,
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

fn content_name(bytes: &[u8]) -> String {
    format!("c{}", blake3::hash(bytes).to_hex())
}

fn state_checksum(bytes: &[u8]) -> String {
    blake3::Hasher::new()
        .update_rayon(bytes)
        .finalize()
        .to_hex()
        .to_string()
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

fn tenant_dir(tenant: &str) -> Result<PathBuf, HandleError> {
    Ok(store()?.0.join(format!("t{}", hex(tenant.as_bytes()))))
}

fn dir_of(tenant: &str, name: &str) -> Result<PathBuf, HandleError> {
    if name.is_empty() || name.len() > MAX_NAME_BYTES {
        return Err(HandleError::invalid(format!(
            "a snapshot's name must be 1 to {MAX_NAME_BYTES} bytes"
        )));
    }
    Ok(tenant_dir(tenant)?.join(format!("s{}", hex(name.as_bytes()))))
}

fn no_snapshot(name: &str) -> HandleError {
    HandleError::new(
        client_api::HandleErrorCode::Unknown,
        format!("no snapshot named `{name}`"),
    )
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
            } else if seen.insert(links::id(&meta, || std::fs::File::open(entry.path()))?) {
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
    held.claim().await.map_err(HandleError::moving)?;
    let _busy = BUSY.lock().await;
    let result = save_claimed(held, tenant, name).await;
    held.unclaim();
    result
}

async fn save_claimed(held: &Held, tenant: &str, name: &str) -> Result<Value, HandleError> {
    let dir = dir_of(tenant, name)?;
    let (root, budget) = store()?;
    let tenant_root = tenant_dir(tenant)?;
    if dir.exists() {
        return Err(HandleError::new(
            client_api::HandleErrorCode::InUse,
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
/// is there already: the file names, and the bytes written. A token key names
/// a prefix, not its exact bytes, so every page is read and hashed.
/// What it puts down under `shared` is named in `created` as it goes, so a
/// save that fails can take it back. A run that would pass `budget`, what the
/// pages may take, is refused before it is written.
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
    let mut files = Vec::with_capacity(set.pages.len());
    let have = {
        let root = root.to_path_buf();
        blocking(move || used(&root)).await?
    };
    let refuse = |total: u64| {
        HandleError::new(
            client_api::HandleErrorCode::SnapshotBudget,
            format!(
                "snapshots would pass the budget by {} bytes; delete one, or raise \
             `[runtime] snapshot_budget`",
                total - budget
            ),
        )
    };
    if have > budget {
        return Err(refuse(have));
    }
    let mut written = 0;
    for run in set.pages.chunks(CHUNK_PAGES) {
        let backings: Vec<_> = run.iter().map(|page| page.backing).collect();
        let bytes = read_pages(engine, stores, &backings).await?;
        let each = bytes.len() / run.len();
        let named: Vec<(String, Vec<u8>)> = bytes
            .chunks(each)
            .map(|page| (content_name(page), page.to_vec()))
            .collect();
        files.extend(named.iter().map(|(name, _)| name.clone()));
        let shared = shared.to_path_buf();
        let fresh: Vec<(String, Vec<u8>)> = {
            let shared = shared.clone();
            blocking(move || {
                let mut seen = HashSet::new();
                Ok(named
                    .into_iter()
                    .filter(|(name, _)| seen.insert(name.clone()) && !shared.join(name).exists())
                    .collect())
            })
            .await?
        };
        let adding: u64 = fresh.iter().map(|(_, bytes)| bytes.len() as u64).sum();
        if have + written + adding > budget {
            return Err(refuse(have + written + adding));
        }
        created.extend(fresh.iter().map(|(name, _)| name.clone()));
        written += blocking(move || {
            let fresh: Vec<_> = fresh.iter().collect();
            // A sync is the cost of a save: they run side by side.
            let each = fresh.len().div_ceil(DISK_THREADS).max(1);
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
                .map(|(_, bytes)| bytes.len() as u64)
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

fn write_shared(shared: &Path, pages: &[&(String, Vec<u8>)]) -> std::io::Result<()> {
    for (name, bytes) in pages {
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
    tmp: PathBuf,
    dir: PathBuf,
) -> Result<Value, HandleError> {
    let (state, state_bytes) = match state {
        Some((saved, bytes)) => (Some(saved), bytes),
        None => (None, Vec::new()),
    };
    let tokens = cursor.tail.map_or(set.folded, u64::from);
    let bytes = spent.bytes + state_bytes.len() as u64;
    let mut manifest = Manifest {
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
        state_hash: None,
    };
    let hashes = token_bytes(&set.pages);
    blocking(move || {
        manifest.state_hash = Some(state_checksum(&state_bytes));
        let text = serde_json::to_vec(&manifest).map_err(std::io::Error::other)?;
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

/// Gives back a name; what its pages share with others stays.
pub(super) async fn delete(tenant: &str, name: &str) -> Result<Value, HandleError> {
    let dir = dir_of(tenant, name)?;
    let root = tenant_dir(tenant)?;
    let _busy = BUSY.lock().await;
    if !dir.exists() {
        return Err(no_snapshot(name));
    }
    let domain = hex(&store_domain(&store_registry::get(0, 0)));
    blocking(move || {
        let gone = root.join(format!("tmp-{}", Uuid::new_v4()));
        std::fs::rename(&dir, &gone)?;
        let manifest: Option<Manifest> = std::fs::read(gone.join(MANIFEST))
            .ok()
            .and_then(|text| serde_json::from_slice(&text).ok());
        std::fs::remove_dir_all(&gone)?;
        let domain = manifest.as_ref().map_or(domain, |m| m.domain.clone());
        for file in manifest.iter().flat_map(|m| m.files.iter()) {
            let page = root.join(SHARED).join(&domain).join(file);
            if std::fs::metadata(&page).is_ok_and(|meta| links::count(&page, &meta).unwrap() == 1) {
                std::fs::remove_file(page)?;
            }
        }
        Ok(())
    })
    .await?;
    Ok(json!({ "ok": true }))
}

pub(super) async fn list(tenant: &str, prefix: &str) -> Result<Value, HandleError> {
    let root = tenant_dir(tenant)?;
    let prefix = prefix.to_string();
    let snapshots = blocking(move || {
        let mut out = Vec::new();
        let entries = match std::fs::read_dir(&root) {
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
            if !name.starts_with(&prefix) {
                continue;
            }
            let Ok(mut file) = std::fs::File::open(entry.path().join(MANIFEST)) else {
                continue;
            };
            let mut text = Vec::new();
            if file.read_to_end(&mut text).is_err() {
                continue;
            }
            let Ok(manifest) = serde_json::from_slice::<Manifest>(&text) else {
                continue;
            };
            let Ok(modified) = file.metadata().and_then(|meta| meta.modified()) else {
                continue;
            };
            let last_used = modified
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_millis();
            out.push(json!({
                "name": name,
                "tokens": manifest.tokens,
                "bytes": manifest.bytes,
                "last_used": last_used,
            }));
        }
        out.sort_by_key(|snapshot| snapshot["name"].to_string());
        Ok(out)
    })
    .await?;
    Ok(json!({ "snapshots": snapshots }))
}

#[cfg(test)]
mod tests;
