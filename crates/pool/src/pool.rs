//! Sealed pages in host memory, by key, the least recently used first to go; and, given a [`Store`], kept there
//! too, so a pool that restarts comes back with what it held. A page in a
//! store is one blob: `PIE2`, its layout's length and layout, its tokens'
//! hashes' count and hashes, then its bytes. (A blob without the mark holds
//! the layout and the bytes alone, as pools wrote before.)
//!
//! The runs a pool is asked to keep whole from token 0 are its groups, as
//! a worker's kept runs are its own. They are kept beside the pages, in the
//! store under [`RUNS`]: each run's length and keys, one after another.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, Mutex};

use crate::store::Store;

use transport::tcp::{
    Answer, Key, Pages, RdmaPoolInfo, RdmaReadLease, RdmaReservation, Source, Stream, Taken,
};

enum PageStorage {
    Heap(Vec<u8>),
    Slab { offset: usize, len: usize },
}

impl PageStorage {
    fn len(&self) -> usize {
        match self {
            Self::Heap(v) => v.len(),
            Self::Slab { len, .. } => *len,
        }
    }
}

struct Page {
    storage: PageStorage,
    meta: Arc<Vec<u8>>,
    /// The page's tokens' hashes; empty when it came without them.
    slots: Vec<Key>,
    used: u64,
}

/// Fixed-address contiguous host-DRAM slab backing 1-sided Shard ↔ Pool RDMA.
struct RdmaSlab {
    /// Declared before `buf` so the NIXL agent is destroyed before `buf` frees.
    #[cfg(feature = "nixl")]
    _nixl: Option<transport::NixlBackend>,
    buf: Box<[u8]>,
    base_addr: u64,
    /// Maximally coalesced free spans (`offset -> byte_len`).
    free: BTreeMap<usize, usize>,
    agent_metadata: Vec<u8>,
}

impl RdmaSlab {
    fn new(capacity: usize, agent_metadata: Vec<u8>) -> Self {
        let buf = vec![0u8; capacity].into_boxed_slice();
        let base_addr = buf.as_ptr() as u64;
        let mut free = BTreeMap::new();
        if capacity > 0 {
            free.insert(0, capacity);
        }
        Self {
            #[cfg(feature = "nixl")]
            _nixl: None,
            buf,
            base_addr,
            free,
            agent_metadata,
        }
    }

    #[cfg(feature = "nixl")]
    fn with_nixl(capacity: usize, agent_name: &str) -> Result<Self, String> {
        use transport::Transport as _;
        let buf = vec![0u8; capacity].into_boxed_slice();
        let base_addr = buf.as_ptr() as u64;
        let nixl = transport::NixlBackend::new(agent_name).map_err(|e| e.to_string())?;
        #[allow(unsafe_code)]
        // SAFETY: `buf` is a fixed-size boxed slice owned by this `RdmaSlab` and
        // declared after `_nixl`, so its virtual address stays live until after
        // `NixlBackend::drop` finishes.
        unsafe {
            nixl.register_dram_region(buf.as_ptr(), buf.len())
                .map_err(|e| e.to_string())?;
        }
        let agent_metadata = nixl.local_metadata().map_err(|e| e.to_string())?;
        let mut free = BTreeMap::new();
        if capacity > 0 {
            free.insert(0, capacity);
        }
        Ok(Self {
            _nixl: Some(nixl),
            buf,
            base_addr,
            free,
            agent_metadata,
        })
    }

    fn alloc(&mut self, len: usize) -> Option<usize> {
        if len == 0 {
            return Some(0);
        }
        let (&start, &avail) = self.free.iter().find(|&(_, &avail)| avail >= len)?;
        self.free.remove(&start);
        if avail > len {
            self.free.insert(start + len, avail - len);
        }
        Some(start)
    }

    fn free(&mut self, mut offset: usize, mut len: usize) {
        if len == 0 {
            return;
        }
        if let Some((&prev_start, &prev_len)) = self.free.range(..offset).next_back()
            && prev_start + prev_len == offset
        {
            self.free.remove(&prev_start);
            offset = prev_start;
            len += prev_len;
        }
        if let Some(next_len) = self.free.remove(&(offset + len)) {
            len += next_len;
        }
        self.free.insert(offset, len);
    }

    fn info(&self) -> RdmaPoolInfo {
        RdmaPoolInfo {
            base_addr: self.base_addr,
            len: self.buf.len() as u64,
            agent_metadata: self.agent_metadata.clone(),
        }
    }
}

struct WriteReservation {
    keys: Vec<Key>,
    from: usize,
    allocs: Vec<(usize, usize)>,
}

/// The key the runs are kept under in a store: no page's, which are
/// hashes.
pub const RUNS: Key = *b"pie-pool: the runs it keeps.....";

/// What a stored page begins with since pages carry their tokens' hashes.
const MARK: &[u8; 4] = b"PIE2";

#[derive(Default)]
struct Inner {
    pages: HashMap<Key, Page>,
    /// `used` → key, the first to go first.
    order: BTreeMap<u64, Key>,
    /// The runs asked to be kept whole, by their last key.
    runs: HashMap<Key, Vec<Key>>,
    clock: u64,
    bytes: usize,
    slab: Option<RdmaSlab>,
    reservations: HashMap<u64, WriteReservation>,
    read_leases: HashMap<u64, Vec<Key>>,
    pinned_counts: HashMap<Key, usize>,
    next_handle_id: u64,
}

impl Inner {
    fn is_pinned(&self, key: &Key) -> bool {
        self.pinned_counts.get(key).copied().unwrap_or(0) > 0
    }

    fn touch(&mut self, key: &Key) {
        self.clock += 1;
        let clock = self.clock;
        if let Some(page) = self.pages.get_mut(key) {
            self.order.remove(&page.used);
            page.used = clock;
            self.order.insert(clock, *key);
        }
    }

    fn remove(&mut self, key: &Key) {
        if let Some(page) = self.pages.remove(key) {
            self.order.remove(&page.used);
            self.bytes -= page.storage.len();
            if let PageStorage::Slab { offset, len } = page.storage
                && let Some(slab) = self.slab.as_mut()
            {
                slab.free(offset, len);
            }
        }
    }

    fn evict_one_unpinned(&mut self, protected: &HashSet<Key>) -> bool {
        let going = self
            .order
            .values()
            .find(|k| !protected.contains(*k) && !self.is_pinned(k))
            .copied();
        match going {
            Some(k) => {
                self.remove(&k);
                true
            }
            None => false,
        }
    }

    fn alloc_slab_with_evict(&mut self, len: usize, protected: &HashSet<Key>) -> Option<usize> {
        loop {
            if let Some(off) = self.slab.as_mut()?.alloc(len) {
                return Some(off);
            }
            if !self.evict_one_unpinned(protected) {
                return None;
            }
        }
    }

    fn page_bytes<'a>(&'a self, page: &'a Page) -> &'a [u8] {
        match &page.storage {
            PageStorage::Heap(v) => v.as_slice(),
            PageStorage::Slab { offset, len } => {
                &self.slab.as_ref().expect("slab page without slab").buf[*offset..*offset + *len]
            }
        }
    }
}

fn encode_runs<'a>(runs: impl Iterator<Item = &'a Vec<Key>>) -> Vec<u8> {
    let mut blob = Vec::new();
    for run in runs {
        blob.extend_from_slice(&(run.len() as u32).to_le_bytes());
        for key in run {
            blob.extend_from_slice(key);
        }
    }
    blob
}

fn decode_runs(mut all: &[u8]) -> Option<Vec<Vec<Key>>> {
    let mut runs = Vec::new();
    while !all.is_empty() {
        let len = u32::from_le_bytes(all.get(..4)?.try_into().ok()?) as usize;
        let keys = all.get(4..4 + 32 * len)?;
        runs.push(keys.chunks(32).map(|key| key.try_into().unwrap()).collect());
        all = &all[4 + 32 * len..];
    }
    Some(runs)
}

/// Pages kept up to `capacity` bytes in memory, and every page sent in the
/// store where there is one.
#[derive(Clone)]
pub struct Pool {
    inner: Arc<Mutex<Inner>>,
    capacity: usize,
    store: Option<Arc<dyn Store>>,
}

fn encode(meta: &[u8], slots: &[Key], bytes: &[u8]) -> Vec<u8> {
    let mut blob = Vec::with_capacity(12 + meta.len() + 32 * slots.len() + bytes.len());
    blob.extend_from_slice(MARK);
    blob.extend_from_slice(&(meta.len() as u32).to_le_bytes());
    blob.extend_from_slice(meta);
    blob.extend_from_slice(&(slots.len() as u32).to_le_bytes());
    for slot in slots {
        blob.extend_from_slice(slot);
    }
    blob.extend_from_slice(bytes);
    blob
}

/// The page's layout, tokens' hashes and bytes.
fn decode(all: &[u8]) -> Option<(Vec<u8>, Vec<Key>, Vec<u8>)> {
    let u32_at = |at: usize| -> Option<usize> {
        Some(u32::from_le_bytes(all.get(at..at + 4)?.try_into().ok()?) as usize)
    };
    let marked = all.get(..4) == Some(MARK.as_slice());
    let mut at = if marked { 4 } else { 0 };
    let len = u32_at(at)?;
    let meta = all.get(at + 4..at + 4 + len)?.to_vec();
    at += 4 + len;
    let mut slots = Vec::new();
    if marked {
        let count = u32_at(at)?;
        at += 4;
        for _ in 0..count {
            slots.push(all.get(at..at + 32)?.try_into().ok()?);
            at += 32;
        }
    }
    Some((meta, slots, all.get(at..)?.to_vec()))
}

impl Pool {
    pub fn new(capacity: usize) -> Self {
        Self {
            inner: Arc::default(),
            capacity,
            store: None,
        }
    }

    /// A pool that also keeps every page it is sent in `store`, and holds
    /// what the store held, its runs among it.
    pub fn with_store(capacity: usize, store: Arc<dyn Store>) -> Self {
        let runs = match store.get(&[RUNS]).remove(0) {
            Some(blob) => decode_runs(&blob).unwrap_or_else(|| {
                tracing::warn!("the pool's kept runs do not read; it keeps none");
                Vec::new()
            }),
            None => Vec::new(),
        };
        let inner = Inner {
            runs: runs
                .into_iter()
                .filter_map(|run| Some((*run.last()?, run)))
                .collect(),
            ..Default::default()
        };
        let pool = Self {
            inner: Arc::new(Mutex::new(inner)),
            capacity,
            store: Some(store),
        };
        tracing::info!(
            pages = pool.keys().len(),
            runs = pool.runs().len(),
            "pool opened its store"
        );
        pool
    }

    /// Attaches a fixed-address contiguous host-DRAM slab to this empty pool
    /// for 1-sided Shard ↔ Pool RDMA transfers.
    pub fn with_rdma_slab(self, agent_metadata: Vec<u8>) -> Self {
        self.inner.lock().unwrap().slab = Some(RdmaSlab::new(self.capacity, agent_metadata));
        self
    }

    /// Attaches a NIXL-registered pinned-DRAM slab (`NIXL_CAPI_MEM_DRAM`) to
    /// this empty pool for direct Shard ↔ Pool RDMA.
    #[cfg(feature = "nixl")]
    pub fn with_nixl_rdma(self, agent_name: &str) -> Result<Self, String> {
        let slab = RdmaSlab::with_nixl(self.capacity, agent_name)?;
        self.inner.lock().unwrap().slab = Some(slab);
        Ok(self)
    }

    /// Returns the advertised RDMA slab descriptor, if an RDMA slab is attached.
    pub fn rdma_info(&self) -> Option<RdmaPoolInfo> {
        self.inner.lock().unwrap().slab.as_ref().map(RdmaSlab::info)
    }

    /// Reserves pinned-DRAM byte offsets inside the Pool's RDMA slab for a
    /// 1-sided RDMA `WRITE` of `keys[from..]`.
    pub fn rdma_reserve_put(
        &self,
        keys: Vec<Key>,
        from: usize,
        page_bytes: usize,
    ) -> Result<RdmaReservation, String> {
        let sent = keys.get(from..).ok_or("the pages start past their run")?;
        let total = page_bytes
            .checked_mul(sent.len())
            .ok_or("RDMA reservation byte size overflow")?;
        if total > self.capacity {
            return Err(format!("{total} bytes are more than this pool holds"));
        }
        let mut inner = self.inner.lock().unwrap();
        if inner.slab.is_none() {
            return Err("RDMA is not enabled on this pool".into());
        }
        let protected: HashSet<Key> = sent.iter().copied().collect();
        let mut allocs = Vec::with_capacity(sent.len());
        for _ in 0..sent.len() {
            if let Some(off) = inner.alloc_slab_with_evict(page_bytes, &protected) {
                allocs.push((off, page_bytes));
            } else {
                if let Some(slab) = inner.slab.as_mut() {
                    for (off, len) in allocs {
                        slab.free(off, len);
                    }
                }
                return Err("pool RDMA slab has insufficient free space (pages pinned)".into());
            }
        }
        let info = inner.slab.as_ref().unwrap().info();
        inner.next_handle_id += 1;
        let reservation_id = inner.next_handle_id;
        let offsets = allocs.iter().map(|(off, _)| *off as u64).collect();
        inner.reservations.insert(
            reservation_id,
            WriteReservation {
                keys,
                from,
                allocs,
            },
        );
        Ok(RdmaReservation {
            reservation_id,
            base_addr: info.base_addr,
            offsets,
            agent_metadata: info.agent_metadata,
        })
    }

    /// Commits a reserved RDMA `WRITE` after the Shard's 1-sided transfer has
    /// completed, publishing the pages into the Pool index with zero host copy.
    pub fn rdma_commit_put(
        &self,
        reservation_id: u64,
        meta: Vec<u8>,
        slots: Vec<Key>,
    ) -> Result<(), String> {
        let res = self
            .inner
            .lock()
            .unwrap()
            .reservations
            .remove(&reservation_id)
            .ok_or_else(|| format!("unknown RDMA write reservation {reservation_id}"))?;
        let count = res.allocs.len();
        let per_page = slots.len().checked_div(count).unwrap_or(0);
        if per_page * count != slots.len() {
            let mut inner = self.inner.lock().unwrap();
            if let Some(slab) = inner.slab.as_mut() {
                for (off, len) in res.allocs {
                    slab.free(off, len);
                }
            }
            return Err("the tokens' hashes do not split into the pages".into());
        }
        let slots_of = |at: usize| &slots[at * per_page..(at + 1) * per_page];

        // Persist to backing store if one is configured (copying outside lock).
        let store_blobs: Vec<(Key, Vec<u8>)> = if self.store.is_some() {
            let inner = self.inner.lock().unwrap();
            let slab = inner.slab.as_ref().ok_or("RDMA slab missing")?;
            res.keys[res.from..]
                .iter()
                .zip(&res.allocs)
                .enumerate()
                .map(|(at, (key, &(off, len)))| {
                    (*key, encode(&meta, slots_of(at), &slab.buf[off..off + len]))
                })
                .collect()
        } else {
            Vec::new()
        };
        if let Some(store) = &self.store {
            store
                .put(&store_blobs)
                .map_err(|e| format!("keeping RDMA pages in the pool's store: {e}"))?;
        }

        let meta_arc = Arc::new(meta);
        {
            let mut inner = self.inner.lock().unwrap();
            for (at, (key, (off, len))) in res.keys[res.from..]
                .iter()
                .zip(res.allocs.into_iter())
                .enumerate()
            {
                if inner.is_pinned(key) && inner.pages.contains_key(key) {
                    if let Some(slab) = inner.slab.as_mut() {
                        slab.free(off, len);
                    }
                    inner.touch(key);
                    continue;
                }
                inner.remove(key);
                inner.clock += 1;
                let used = inner.clock;
                inner.bytes += len;
                inner.order.insert(used, *key);
                inner.pages.insert(
                    *key,
                    Page {
                        storage: PageStorage::Slab { offset: off, len },
                        meta: meta_arc.clone(),
                        slots: slots_of(at).to_vec(),
                        used,
                    },
                );
            }
        }

        if let Some(last) = res.keys.last() {
            let held: HashSet<Key> = self.keys().into_iter().collect();
            let blob = {
                let mut inner = self.inner.lock().unwrap();
                inner.runs.insert(*last, res.keys.clone());
                inner
                    .runs
                    .retain(|_, run| run.iter().all(|key| held.contains(key)));
                encode_runs(inner.runs.values())
            };
            if let Some(store) = &self.store {
                store
                    .put(&[(RUNS, blob)])
                    .map_err(|e| format!("keeping the pool's runs in its store: {e}"))?;
            }
        }
        Ok(())
    }

    /// Acquires a pinned-DRAM read lease for `keys[from..]`, preventing LRU
    /// eviction of those slab spans until [`Self::rdma_release_get`] is called.
    pub fn rdma_locate_get(&self, keys: &[Key], from: usize) -> Result<RdmaReadLease, String> {
        let want = keys.get(from..).ok_or("past the run")?;
        // Promote any cold backing-store pages into memory first.
        let missing: Vec<Key> = {
            let inner = self.inner.lock().unwrap();
            if inner.slab.is_none() {
                return Err("RDMA is not enabled on this pool".into());
            }
            want.iter()
                .filter(|k| !inner.pages.contains_key(*k))
                .copied()
                .collect()
        };
        let mut stored: HashMap<Key, Vec<u8>> = match (&self.store, missing.is_empty()) {
            (Some(store), false) => missing
                .iter()
                .zip(store.get(&missing))
                .filter_map(|(key, blob)| Some((*key, blob?)))
                .collect(),
            _ => HashMap::new(),
        };

        let protected: HashSet<Key> = want.iter().copied().collect();
        let mut inner = self.inner.lock().unwrap();
        for (at, key) in want.iter().enumerate() {
            if !inner.pages.contains_key(key) {
                let (page_meta, page_slots, bytes) = stored
                    .remove(key)
                    .as_deref()
                    .and_then(decode)
                    .ok_or_else(|| format!("page {} of the run is not here", from + at))?;
                let off = inner
                    .alloc_slab_with_evict(bytes.len(), &protected)
                    .ok_or("pool RDMA slab full while promoting store page")?;
                inner.slab.as_mut().unwrap().buf[off..off + bytes.len()].copy_from_slice(&bytes);
                inner.clock += 1;
                let used = inner.clock;
                let len = bytes.len();
                inner.bytes += len;
                inner.order.insert(used, *key);
                inner.pages.insert(
                    *key,
                    Page {
                        storage: PageStorage::Slab { offset: off, len },
                        meta: Arc::new(page_meta),
                        slots: page_slots,
                        used,
                    },
                );
            }
        }

        let mut offsets = Vec::with_capacity(want.len());
        let mut page_bytes: Option<usize> = None;
        let mut meta: Option<Arc<Vec<u8>>> = None;
        let mut slots: Option<Vec<Key>> = Some(Vec::new());
        for (at, key) in want.iter().enumerate() {
            let page = inner
                .pages
                .get(key)
                .ok_or_else(|| format!("page {} of the run is not here", from + at))?;
            let PageStorage::Slab { offset, len } = page.storage else {
                return Err("page is not resident in RDMA slab".into());
            };
            match page_bytes {
                Some(pb) if pb != len => {
                    return Err("the run's pages have mismatched byte lengths".into());
                }
                Some(_) => {}
                None => page_bytes = Some(len),
            }
            match &meta {
                Some(m) if **m != *page.meta => {
                    return Err("the run's pages are laid out differently".into());
                }
                Some(_) => {}
                None => meta = Some(page.meta.clone()),
            }
            match (&mut slots, page.slots.is_empty()) {
                (Some(all), false) => all.extend_from_slice(&page.slots),
                _ => slots = None,
            }
            offsets.push(offset as u64);
        }

        for key in want {
            inner.touch(key);
            *inner.pinned_counts.entry(*key).or_insert(0) += 1;
        }
        inner.next_handle_id += 1;
        let lease_id = inner.next_handle_id;
        inner.read_leases.insert(lease_id, want.to_vec());
        let info = inner.slab.as_ref().unwrap().info();
        Ok(RdmaReadLease {
            lease_id,
            base_addr: info.base_addr,
            page_bytes: page_bytes.unwrap_or(0) as u64,
            offsets,
            meta: meta.map(|m| (*m).clone()).unwrap_or_default(),
            slots: slots.unwrap_or_default(),
            agent_metadata: info.agent_metadata,
        })
    }

    /// Releases a pinned-DRAM read lease once the 1-sided RDMA `READ` finishes.
    pub fn rdma_release_get(&self, lease_id: u64) -> Result<(), String> {
        let mut inner = self.inner.lock().unwrap();
        if let Some(keys) = inner.read_leases.remove(&lease_id) {
            for key in keys {
                if let Some(count) = inner.pinned_counts.get_mut(&key) {
                    *count = count.saturating_sub(1);
                    if *count == 0 {
                        inner.pinned_counts.remove(&key);
                    }
                }
            }
        }
        Ok(())
    }

    /// Keeps `pages`, those of `keys[from..]`, as [`Self::put`],
    /// and the run `keys` (from token 0) whole: one of
    /// [`Self::runs`] while every page of it is here.
    pub fn put_run(&self, keys: &[Key], from: usize, pages: Pages) -> Result<(), String> {
        let sent = keys.get(from..).ok_or("the pages start past their run")?;
        self.put(sent, pages)?;
        let Some(last) = keys.last() else {
            return Ok(());
        };
        let held: HashSet<Key> = self.keys().into_iter().collect();
        let blob = {
            let mut inner = self.inner.lock().unwrap();
            inner.runs.insert(*last, keys.to_vec());
            inner
                .runs
                .retain(|_, run| run.iter().all(|key| held.contains(key)));
            encode_runs(inner.runs.values())
        };
        if let Some(store) = &self.store {
            store
                .put(&[(RUNS, blob)])
                .map_err(|e| format!("keeping the pool's runs in its store: {e}"))?;
        }
        Ok(())
    }

    /// Keeps `pages`, one per key, letting the least recently used go to
    /// make room; refuses what is larger than the pool.
    pub fn put(&self, keys: &[Key], pages: Pages) -> Result<(), String> {
        let page_bytes = pages.page_bytes();
        if keys.len() != pages.count || page_bytes * pages.count != pages.data.len() {
            return Err("the pages do not match their keys".into());
        }
        let per_page = pages.slots.len().checked_div(pages.count).unwrap_or(0);
        if per_page * pages.count != pages.slots.len() {
            return Err("the tokens' hashes do not split into the pages".into());
        }
        let slots_of = |at: usize| &pages.slots[at * per_page..(at + 1) * per_page];
        // With a store every page is kept there and memory caches what
        // fits; without one, more than memory holds is refused.
        if self.store.is_none() && page_bytes * keys.len() > self.capacity {
            return Err(format!(
                "{} bytes are more than this pool holds",
                page_bytes * keys.len()
            ));
        }
        if let Some(store) = &self.store {
            let blobs: Vec<(Key, Vec<u8>)> = keys
                .iter()
                .zip(pages.data.chunks(page_bytes.max(1)))
                .enumerate()
                .map(|(at, (key, bytes))| (*key, encode(&pages.meta, slots_of(at), bytes)))
                .collect();
            store
                .put(&blobs)
                .map_err(|e| format!("keeping pages in the pool's store: {e}"))?;
        }
        let meta = Arc::new(pages.meta);
        let sent: HashSet<Key> = keys.iter().copied().collect();
        let mut inner = self.inner.lock().unwrap();
        for (at, (key, bytes)) in keys
            .iter()
            .zip(pages.data.chunks(page_bytes.max(1)))
            .enumerate()
        {
            inner.remove(key);
            if bytes.len() > self.capacity {
                continue;
            }
            let storage = if inner.slab.is_some() {
                match inner.alloc_slab_with_evict(bytes.len(), &sent) {
                    Some(offset) => {
                        inner.slab.as_mut().unwrap().buf[offset..offset + bytes.len()]
                            .copy_from_slice(bytes);
                        PageStorage::Slab {
                            offset,
                            len: bytes.len(),
                        }
                    }
                    None => {
                        if self.store.is_none() {
                            return Err("this pool holds no more than the pages it was sent".into());
                        }
                        continue;
                    }
                }
            } else {
                // Room is not made from the pages this put keeps.
                while inner.bytes + bytes.len() > self.capacity {
                    if !inner.evict_one_unpinned(&sent) {
                        break;
                    }
                }
                if inner.bytes + bytes.len() > self.capacity {
                    if self.store.is_none() {
                        return Err("this pool holds no more than the pages it was sent".into());
                    }
                    continue;
                }
                PageStorage::Heap(bytes.to_vec())
            };
            inner.clock += 1;
            let used = inner.clock;
            inner.bytes += storage.len();
            inner.order.insert(used, *key);
            inner.pages.insert(
                *key,
                Page {
                    storage,
                    meta: meta.clone(),
                    slots: slots_of(at).to_vec(),
                    used,
                },
            );
        }
        Ok(())
    }

    /// Pages `keys[from..]`, if all of them are here and laid out alike.
    pub fn get(&self, keys: &[Key], from: usize) -> Result<Pages, String> {
        let want = keys.get(from..).ok_or("past the run")?;
        // What memory lacks is read from the store in one batch, outside
        // the lock: a store may be across a network.
        let missing: Vec<Key> = {
            let inner = self.inner.lock().unwrap();
            want.iter()
                .filter(|key| !inner.pages.contains_key(*key))
                .copied()
                .collect()
        };
        let mut stored: HashMap<Key, Vec<u8>> = match (&self.store, missing.is_empty()) {
            (Some(store), false) => missing
                .iter()
                .zip(store.get(&missing))
                .filter_map(|(key, blob)| Some((*key, blob?)))
                .collect(),
            _ => HashMap::new(),
        };
        let mut inner = self.inner.lock().unwrap();
        let mut data = Vec::new();
        let mut meta: Option<Arc<Vec<u8>>> = None;
        // A run's hashes go out only if every page of it has them.
        let mut slots: Option<Vec<Key>> = Some(Vec::new());
        for (at, key) in want.iter().enumerate() {
            if let Some(page) = inner.pages.get(key) {
                match (&mut slots, page.slots.is_empty()) {
                    (Some(all), false) => all.extend_from_slice(&page.slots),
                    _ => slots = None,
                }
                match &meta {
                    Some(m) if **m != *page.meta => {
                        return Err("the run's pages are laid out differently".into());
                    }
                    Some(_) => {}
                    None => meta = Some(page.meta.clone()),
                }
                data.extend_from_slice(inner.page_bytes(page));
            } else {
                let (page_meta, page_slots, bytes) = stored
                    .remove(key)
                    .as_deref()
                    .and_then(decode)
                    .ok_or_else(|| format!("page {} of the run is not here", from + at))?;
                match (&mut slots, page_slots.is_empty()) {
                    (Some(all), false) => all.extend(page_slots),
                    _ => slots = None,
                }
                match &meta {
                    Some(m) if **m != page_meta => {
                        return Err("the run's pages are laid out differently".into());
                    }
                    Some(_) => {}
                    None => meta = Some(Arc::new(page_meta)),
                }
                data.extend_from_slice(&bytes);
            }
        }
        for key in want {
            inner.touch(key);
        }
        Ok(Pages {
            data,
            count: want.len(),
            meta: meta.map(|meta| (*meta).clone()).unwrap_or_default(),
            slots: slots.unwrap_or_default(),
        })
    }

    /// Every key held, in memory or in the store: what the pool reports to
    /// the directory.
    pub fn keys(&self) -> Vec<Key> {
        let mut keys: HashSet<Key> = self.inner.lock().unwrap().pages.keys().copied().collect();
        if let Some(store) = &self.store {
            keys.extend(store.keys());
        }
        keys.remove(&RUNS);
        keys.into_iter().collect()
    }

    /// The runs asked to be kept whole ([`Self::put_run`]) whose every page
    /// is held: the groups the pool reports to the directory.
    pub fn runs(&self) -> Vec<Vec<Key>> {
        let held: HashSet<Key> = self.keys().into_iter().collect();
        self.inner
            .lock()
            .unwrap()
            .runs
            .values()
            .filter(|run| run.iter().all(|key| held.contains(key)))
            .cloned()
            .collect()
    }

    pub fn bytes(&self) -> usize {
        self.inner.lock().unwrap().bytes
    }
}

/// Reads and writes may touch the store: off the async threads.
impl Source for Pool {
    fn read(&self, keys: Vec<Key>, from: u32) -> Answer {
        let pool = self.clone();
        Box::pin(async move {
            tokio::task::spawn_blocking(move || pool.get(&keys, from as usize))
                .await
                .map_err(|e| e.to_string())?
                .map(Stream::of)
        })
    }

    /// A worker's own push.
    fn write(&self, keys: Vec<Key>, from: u32, pages: Pages) -> Taken {
        let pool = self.clone();
        Box::pin(async move {
            tokio::task::spawn_blocking(move || pool.put_run(&keys, from as usize, pages))
                .await
                .map_err(|e| e.to_string())?
        })
    }

    fn rdma_info(&self) -> Option<RdmaPoolInfo> {
        Pool::rdma_info(self)
    }

    fn rdma_reserve_put(
        &self,
        keys: Vec<Key>,
        from: u32,
        page_bytes: u64,
    ) -> Result<RdmaReservation, String> {
        Pool::rdma_reserve_put(self, keys, from as usize, page_bytes as usize)
    }

    fn rdma_commit_put(
        &self,
        reservation_id: u64,
        meta: Vec<u8>,
        slots: Vec<Key>,
    ) -> Result<(), String> {
        Pool::rdma_commit_put(self, reservation_id, meta, slots)
    }

    fn rdma_locate_get(&self, keys: Vec<Key>, from: u32) -> Result<RdmaReadLease, String> {
        Pool::rdma_locate_get(self, &keys, from as usize)
    }

    fn rdma_release_get(&self, lease_id: u64) -> Result<(), String> {
        Pool::rdma_release_get(self, lease_id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::Dir;

    /// `count` pages of 8 bytes of `n`, two tokens a page, page `p`'s hashed
    /// `n + p`.
    fn pages(n: u8, count: usize) -> Pages {
        Pages {
            data: vec![n; 8 * count],
            count,
            meta: b"layout".to_vec(),
            slots: (0..count).flat_map(|p| [[n + p as u8; 32]; 2]).collect(),
        }
    }

    #[test]
    fn a_run_comes_back_whole_and_the_oldest_go_first() {
        let pool = Pool::new(32);
        let keys = [[1u8; 32], [2u8; 32], [3u8; 32]];
        pool.put(&keys, pages(9, 3)).unwrap();
        let got = pool.get(&keys, 1).unwrap();
        assert_eq!(
            (got.count, got.data.len(), got.meta.as_slice()),
            (2, 16, &b"layout"[..])
        );
        assert_eq!(got.slots, [[10u8; 32], [10u8; 32], [11u8; 32], [11u8; 32]]);
        // Reading pages 1.. made page 0 the oldest: a fifth page's room is
        // made from it.
        pool.put(&[[4u8; 32], [5u8; 32]], pages(7, 2)).unwrap();
        assert_eq!(pool.bytes(), 32);
        assert!(pool.get(&keys, 0).is_err(), "page 0 went");
        assert!(pool.get(&keys, 1).is_ok(), "and only it: the rest fit");
        assert!(
            pool.put(&keys, pages(1, 5)).is_err(),
            "more than the pool holds"
        );
    }

    #[test]
    fn a_pool_with_a_directory_comes_back_with_what_it_held() {
        let dir = std::env::temp_dir().join(format!("pie-pool-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let keys = [[1u8; 32], [2u8; 32]];
        {
            let pool = Pool::with_store(8, Arc::new(Dir::open(dir.clone()).unwrap()));
            pool.put(&keys, pages(3, 2)).unwrap();
            // Memory holds one page; the other is in the store alone.
            assert_eq!(pool.bytes(), 8);
            assert_eq!(pool.get(&keys, 0).unwrap().data, vec![3u8; 16]);
        }
        let reopened = Pool::with_store(8, Arc::new(Dir::open(dir.clone()).unwrap()));
        let mut held = reopened.keys();
        held.sort();
        assert_eq!(held, keys.to_vec());
        let got = reopened.get(&keys, 0).unwrap();
        assert_eq!((got.count, got.meta.as_slice()), (2, &b"layout"[..]));
        assert_eq!(got.slots, [[3u8; 32], [3u8; 32], [4u8; 32], [4u8; 32]]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_full_pool_lets_the_least_recently_used_run_go() {
        let pool = Pool::new(32);
        let (a, b, c) = (
            [[1u8; 32], [2u8; 32]],
            [[3u8; 32], [4u8; 32]],
            [[5u8; 32], [6u8; 32]],
        );
        pool.put_run(&a, 0, pages(1, 2)).unwrap();
        pool.put_run(&b, 0, pages(3, 2)).unwrap();
        pool.get(&a, 0).unwrap();
        pool.put_run(&c, 0, pages(5, 2)).unwrap();
        let mut runs: Vec<Key> = pool.runs().iter().map(|run| run[1]).collect();
        runs.sort();
        assert_eq!(runs, [a[1], c[1]]);
    }

    #[test]
    fn a_pool_reports_the_runs_it_holds_whole_and_its_store_keeps_them() {
        let dir = std::env::temp_dir().join(format!("pie-pool-runs-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let run = [[1u8; 32], [2u8; 32]];
        let prefix = [[1u8; 32]];
        {
            let pool = Pool::with_store(8, Arc::new(Dir::open(dir.clone()).unwrap()));
            pool.put_run(&run, 0, pages(3, 2)).unwrap();
            pool.put_run(&prefix, 0, pages(3, 1)).unwrap();
            // Pages sent alone make no run.
            pool.put(&[[9u8; 32]], pages(9, 1)).unwrap();
            let mut runs = pool.runs();
            runs.sort();
            assert_eq!(runs, [prefix.to_vec(), run.to_vec()]);
        }
        let reopened = Pool::with_store(8, Arc::new(Dir::open(dir.clone()).unwrap()));
        let mut runs = reopened.runs();
        runs.sort();
        assert_eq!(runs, [prefix.to_vec(), run.to_vec()]);
        let mut held = reopened.keys();
        held.sort();
        assert_eq!(held, [run[0], run[1], [9u8; 32]], "the runs are no page");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_run_a_worker_pushes_is_kept_as_a_run() {
        let pool = Pool::new(16);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        tokio::spawn(transport::tcp::serve(listener, Arc::new(pool.clone())));
        let (prefix, run) = ([[1u8; 32]], [[1u8; 32], [2u8; 32]]);
        transport::tcp::put(&addr, &prefix, 0, &pages(1, 1))
            .await
            .unwrap();
        // The run is pushed from the page the pool was not sent.
        transport::tcp::put(&addr, &run, 1, &pages(2, 1))
            .await
            .unwrap();
        let mut runs = pool.runs();
        runs.sort();
        assert_eq!(runs, [prefix.to_vec(), run.to_vec()]);
        assert_eq!(
            pool.get(&run, 0).unwrap().data,
            [[1u8; 8], [2u8; 8]].concat()
        );
    }

    #[test]
    fn a_run_with_a_page_sent_without_its_hashes_goes_out_without_any() {
        let pool = Pool::new(64);
        let keys = [[1u8; 32], [2u8; 32]];
        pool.put(&keys[..1], pages(5, 1)).unwrap();
        let bare = Pages {
            slots: Vec::new(),
            ..pages(6, 1)
        };
        pool.put(&keys[1..], bare).unwrap();
        let got = pool.get(&keys, 0).unwrap();
        assert_eq!(got.count, 2);
        assert!(got.slots.is_empty(), "half a run's hashes name nothing");
    }

    #[test]
    fn rdma_slab_reserve_commit_locate_pin_eviction_and_tcp_interop() {
        let pool = Pool::new(24).with_rdma_slab(b"mock-nixl-agent-md".to_vec());
        let info = pool.rdma_info().expect("rdma slab advertised");
        assert_eq!(info.len, 24);
        assert_eq!(info.agent_metadata, b"mock-nixl-agent-md");

        let k1 = [[1u8; 32], [2u8; 32]];
        let res = pool.rdma_reserve_put(k1.to_vec(), 0, 8).unwrap();
        assert_eq!(res.offsets.len(), 2);
        #[allow(unsafe_code)]
        // SAFETY: `res.offsets` were just reserved inside the live `pool`'s fixed-size
        // RDMA slab and are exclusively owned by this reservation until `rdma_commit_put`.
        unsafe {
            let p0 = (res.base_addr + res.offsets[0]) as *mut u8;
            let p1 = (res.base_addr + res.offsets[1]) as *mut u8;
            std::ptr::copy_nonoverlapping([0x11u8; 8].as_ptr(), p0, 8);
            std::ptr::copy_nonoverlapping([0x22u8; 8].as_ptr(), p1, 8);
        }
        pool.rdma_commit_put(res.reservation_id, b"layout".to_vec(), Vec::new())
            .unwrap();
        assert_eq!(pool.bytes(), 16);

        // Interop: pages committed via 1-sided RDMA are immediately readable via TCP `get`.
        let via_get = pool.get(&k1, 0).unwrap();
        assert_eq!(via_get.data, [[0x11u8; 8], [0x22u8; 8]].concat());

        // Pin k1 via RDMA read lease: evicting k1 must be blocked while leased!
        let lease = pool.rdma_locate_get(&k1, 0).unwrap();
        assert_eq!(lease.page_bytes, 8);
        assert_eq!(lease.offsets.len(), 2);
        assert!(
            pool.rdma_reserve_put(vec![[3u8; 32], [4u8; 32]], 0, 8)
                .is_err(),
            "pinned pages must not be evicted while RDMA read lease is active"
        );

        // Release lease -> LRU eviction + slab coalescing frees space for new pages!
        pool.rdma_release_get(lease.lease_id).unwrap();
        let res2 = pool
            .rdma_reserve_put(vec![[3u8; 32], [4u8; 32]], 0, 8)
            .unwrap();
        pool.rdma_commit_put(res2.reservation_id, b"layout".to_vec(), Vec::new())
            .unwrap();
        assert!(pool.rdma_locate_get(&[[3u8; 32], [4u8; 32]], 0).is_ok());
    }
}
