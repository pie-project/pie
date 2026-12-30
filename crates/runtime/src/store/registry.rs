use std::sync::atomic::Ordering;
use std::sync::{Arc, LazyLock, Mutex, RwLock};

use super::chunks::{Seats, ShapePool, StorePools};
use super::kv::KvStore;
use super::rs::RsStore;
use super::shared::Shared;
use super::slots::ShapeKind;

static KV_TAINTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

struct KvTaintOnPanic;

impl Drop for KvTaintOnPanic {
    fn drop(&mut self) {
        if std::thread::panicking() {
            KV_TAINTED.store(true, Ordering::SeqCst);
        }
    }
}

#[inline(always)]
pub fn with_kv_lock<T>(
    store: &parking_lot::Mutex<KvStore>,
    tag: &'static str,
    operation: impl FnOnce(&mut KvStore) -> T,
) -> T {
    assert!(
        !KV_TAINTED.load(Ordering::Relaxed),
        "KV store tainted by an earlier panic mid-mutation ({tag})"
    );
    let taint = KvTaintOnPanic;
    let mut guard = store.lock();
    let result = operation(&mut guard);
    drop(guard);
    drop(taint);
    result
}

#[derive(Clone)]
pub struct Stores {
    pub kv: Arc<parking_lot::Mutex<KvStore>>,
    pub rs: Arc<Mutex<RsStore>>,
    pub seats: Arc<Mutex<Seats>>,
    pub kv_page_size: u32,
    /// The tokens one sequence holds (0: unbounded), as the engine states
    /// them: not rounded to its pages, whose last may stand part empty.
    pub context: u64,
    /// Whether a row takes kv pages: not in a pool whose program states no
    /// kv layers (no kv list, not even one of no bytes beside windowed
    /// rows), which holds its rows at none. A set's ledger (its slots,
    /// its fold) is kept all the same; its checkpoints are keyed by its
    /// pages, so such a pool keeps none.
    pub rows_take_pages: bool,
    /// The engine's shared chunk pool, where it states one: the stores
    /// draw their ids from it, and lanes name their slots by its shapes.
    pub shared: Option<Shared>,
}

impl Stores {
    /// The rows of a kv page: none where rows take no pages.
    pub fn page_rows(&self) -> Option<u32> {
        self.rows_take_pages.then_some(self.kv_page_size)
    }
}

static REGISTRY: LazyLock<boxcar::Vec<RwLock<Vec<Option<Stores>>>>> =
    LazyLock::new(boxcar::Vec::new);

#[cfg(test)]
pub fn register_model(kv_page_size: u32, num_kv_pages: &[usize], num_slots: &[usize]) -> usize {
    register_model_with_swap(
        kv_page_size,
        num_kv_pages,
        &num_slots
            .iter()
            .map(|&slots| StatePool {
                slots: slots as u32,
                ..StatePool::default()
            })
            .collect::<Vec<_>>(),
        &vec![0; num_kv_pages.len()],
    )
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, Default)]
pub struct StatePool {
    pub slots: u32,
    pub pages: u32,
}

/// Stores of pinned pools, no shared pool: the counts each engine's pools hold.
#[cfg(test)]
pub fn register_model_with_swap(
    kv_page_size: u32,
    num_kv_pages: &[usize],
    state: &[StatePool],
    max_context: &[usize],
) -> usize {
    use super::chunks::ShapeRun;
    let engines: Vec<EngineStores> = (0..num_kv_pages.len())
        .map(|d| {
            let pool = state.get(d).copied().unwrap_or_default();
            let run = |device: u32| ShapeRun {
                device,
                ..ShapeRun::default()
            };
            EngineStores {
                pools: StorePools {
                    shared: false,
                    page_size: kv_page_size,
                    kv: run(num_kv_pages[d] as u32),
                    state: run(pool.slots),
                    buffer: run(pool.pages),
                },
                max_context: max_context.get(d).copied().unwrap_or(0),
                shared: None,
            }
        })
        .collect();
    register_model_with_chunks(kv_page_size, &engines)
}

/// One engine's stores: its pools as chunks, its longest context, and the
/// shared pool the stores draw from where it states one.
#[derive(Clone, Debug, Default)]
pub struct EngineStores {
    pub pools: StorePools,
    pub max_context: usize,
    pub shared: Option<Shared>,
}

/// Registers a model whose engines state their pools as `engines` say.
pub fn register_model_with_chunks(kv_page_size: u32, engines: &[EngineStores]) -> usize {
    let stores: Vec<Option<Stores>> = engines
        .iter()
        .map(|engine| {
            let pools = &engine.pools;
            if let Some(shared) = &engine.shared {
                return Some(shared_stores(shared, kv_page_size, engine.max_context));
            }
            let mut kv = KvStore::with_pages(pools.kv, rand::random::<[u8; 32]>());
            if let Some(identity) = crate::model::identity() {
                kv.set_domain(identity.domain());
            }
            // KV alone resumes a model only when it has no recurrent state.
            kv.set_keeps(pools.state.device == 0);
            kv.set_page_size(kv_page_size);
            let kv = Arc::new(parking_lot::Mutex::new(kv));
            let slots = pools.state.device;
            let max_context = engine.max_context;
            let rs = RsStore::of(&StorePools {
                page_size: kv_page_size,
                ..*pools
            });
            Some(Stores {
                kv,
                rs: Arc::new(Mutex::new(rs)),
                seats: Arc::new(Mutex::new(Seats::new(slots))),
                kv_page_size,
                context: max_context as u64,
                rows_take_pages: pools.kv.device > 0,
                shared: None,
            })
        })
        .collect();
    // An index a reset freed is taken again, the lowest first, so the next
    // boot's model is 0.
    let freed = {
        let mut freed = FREED.lock().unwrap();
        freed.pop_first()
    };
    if let Some(idx) = freed {
        *REGISTRY[idx].write().unwrap() = stores;
        return idx;
    }
    REGISTRY.push(RwLock::new(stores))
}

// A test's own kv seed for the shared stores it registers on its thread
// ([`set_test_kv_seed`]): a seeded simulation's page keys, and every order
// read from them, the same on each run.
#[cfg(test)]
thread_local! {
    static TEST_KV_SEED: std::cell::Cell<Option<[u8; 32]>> = const { std::cell::Cell::new(None) };
}

/// Seeds the kv stores this thread registers next with `seed` (`None`:
/// random again).
#[cfg(test)]
pub fn set_test_kv_seed(seed: Option<[u8; 32]>) {
    TEST_KV_SEED.with(|cell| cell.set(seed));
}

fn kv_seed() -> [u8; 32] {
    #[cfg(test)]
    if let Some(seed) = TEST_KV_SEED.with(std::cell::Cell::get) {
        return seed;
    }
    rand::random::<[u8; 32]>()
}

/// The indices [`reset`] emptied.
static FREED: Mutex<std::collections::BTreeSet<usize>> =
    Mutex::new(std::collections::BTreeSet::new());

/// Empties every model's stores, for [`crate::bootstrap::reset`].
pub(crate) fn reset() {
    KV_TAINTED.store(false, std::sync::atomic::Ordering::Release);
    let mut freed = FREED.lock().unwrap();
    for (idx, model) in REGISTRY.iter() {
        model.write().unwrap().clear();
        freed.insert(idx);
    }
}

/// The stores of an engine whose pool is `shared`: kv pages are the list
/// shape's slot refs, the rs store's state slots its records. Its seats take
/// no memory and are as many as a stateless model's: each lane that keeps a
/// state names its record, which the pool holds or does not.
pub fn shared_stores(shared: &Shared, kv_page_size: u32, max_context: usize) -> Stores {
    let (list, records) = {
        let pool = shared.lock().unwrap();
        (pool.list(), pool.records_most())
    };
    let pages = list.map_or_else(
        || ShapePool::new(ShapeKind::List, 0, 0, 0),
        |list| ShapePool::shared(shared, list),
    );
    let mut kv = KvStore::with_pool(pages, kv_seed());
    if let Some(list) = list {
        kv.set_shape(list.id);
    }
    if let Some(identity) = crate::model::identity() {
        kv.set_domain(identity.domain());
    }
    let kv = Arc::new(parking_lot::Mutex::new(kv));
    let rs = RsStore::shared(shared);
    {
        let mut kv = kv.lock();
        kv.set_keeps(records == 0);
        kv.set_page_size(kv_page_size);
    }
    Stores {
        kv: Arc::clone(&kv),
        rs: Arc::new(Mutex::new(rs)),
        seats: Arc::new(Mutex::new(Seats::new(0))),
        kv_page_size,
        context: max_context as u64,
        // A kv list of no bytes (a load windowed in every kv row) is paged
        // all the same: its lanes name its slot refs, as any list's do.
        rows_take_pages: list.is_some(),
        shared: Some(Arc::clone(shared)),
    }
}

pub fn get(model_idx: usize, engine_idx: usize) -> Stores {
    try_get(model_idx, engine_idx).unwrap_or_else(|| {
        panic!("store registry: no stores for model {model_idx} engine {engine_idx}")
    })
}

pub fn try_get(model_idx: usize, engine_idx: usize) -> Option<Stores> {
    REGISTRY
        .get(model_idx)?
        .read()
        .unwrap()
        .get(engine_idx)
        .cloned()
        .flatten()
}

pub fn all_for_model(model_idx: usize) -> Vec<Stores> {
    REGISTRY
        .get(model_idx)
        .map(|stores| stores.read().unwrap().iter().flatten().cloned().collect())
        .unwrap_or_default()
}
