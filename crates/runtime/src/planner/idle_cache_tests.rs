//! While idle cache holds what a head lacks, the planner finds a step.

use super::super::proc::{PendingBind, Residency};
use super::super::wait::WaitKind;
use super::*;
use crate::store::kv::KvStore;
use crate::store::kv::page_table::WorkingSetId;
use crate::store::kv::write::PageCommit;

/// The chunks the budget leaves for kv and state.
const ROOM: u32 = 24;

/// A set of `pages` whole pages no other has, sealed: let go, it is cache.
pub(super) fn shared_set(kv: &mut KvStore, token: u32, pages: u32) -> WorkingSetId {
    let ws = kv.create_shared_working_set();
    let indexes: Vec<u64> = kv.reserve(ws, u64::from(pages)).unwrap().collect();
    let mut granted = kv.reserve_device_pages(pages as usize).expect("it fits");
    let prepared = (kv.prepare_write_reserved(ws, &indexes, &mut granted)).unwrap();
    let commits: Vec<PageCommit> = (0..pages)
        .map(|_| PageCommit {
            token_hashes: Vec::new(),
            page_hash: None,
        })
        .collect();
    let seq = kv.publish_prepared(prepared, &commits).unwrap();
    kv.settle(seq);
    let tokens = vec![token; (pages * PAGE_TOKENS) as usize];
    let slots = kv.slot_hashes(ws, 0, &tokens, 16).unwrap().unwrap();
    kv.seal_rows(ws, 0, &slots, 16, &[]).unwrap();
    kv.keep_checkpoint(ws, u64::from(pages), None);
    ws
}

/// What the head asks, nothing else running.
#[derive(Debug, Clone, Copy)]
enum Asks {
    /// A grown set's pages.
    Pages(u32),
    /// A state record.
    Record,
    /// To come back with `kv` pages, its bind asking `chunks` whole ones.
    Restore { kv: u32, chunks: u32 },
}

/// Pages held and idle lie spread over the pool's chunks as chats came and
/// went, and one head asks what stands free only with idle cache gone.
/// Nothing is in flight. It is served, whatever the spread.
#[tokio::test(flavor = "current_thread")]
async fn a_head_is_served_while_idle_cache_holds_what_it_lacks() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let mut asked = [0; 3];
    for seed in 0..300u64 {
        let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        let tracker = Arc::new(VmTracker::new(64));
        let model = budgeted_model(&tracker, None);
        let port = Arc::new(RegistryPool::new(model, 0, true).with_vm_swap_pages(4096));
        tracker.on_capacity(stated(ROOM));
        let stores = get(model, 0);
        (stores.shared.as_ref().unwrap().lock().unwrap()).shard_packs_records();
        let planner = Arc::new(ResidencyPlanner::new(port.clone() as Arc<dyn PoolPort>));
        planner.arm_drain_task();
        let (pid, residency) = process(&planner);
        // Sets of few pages, the head's own among them, until the pool is
        // full: whose pages share a chunk is chance. Some leave no cache, and
        // their pages stand free between the others'.
        let field = seed == 0;
        let (mut left, mut own, mut cached) = (ROOM * LIST, 0, 0);
        let (mut chats, mut gone) = (Vec::new(), Vec::new());
        let most_own = if field { 0 } else { rng.next(5) as u32 * LIST };
        let holes = 3 + rng.next(20);
        while left > 0 {
            // The field's: cache in every chunk, and room for two pages more,
            // which the pages gathered for the head then take.
            let hole = left % LIST == 2;
            let pages = match field {
                true if hole => 2,
                true => LIST - 2,
                false => (1 + rng.next(9) as u32).min(left),
            };
            left -= pages;
            crate::store::registry::with_kv_lock(&stores.kv, "test-fill", |kv| {
                if own + pages <= most_own && rng.next(3) == 0 {
                    own += pages;
                    let ws = kv_set_in(kv, u64::from(pages));
                    residency.lock().unwrap().kv_working_sets.insert(
                        (model, 0, ws),
                        crate::store::kv::working_set::KvSuspendHandle::detached(),
                    );
                } else if if field { hole } else { rng.next(holes) == 0 } {
                    gone.push(kv_set_in(kv, u64::from(pages)));
                } else {
                    cached += pages;
                    chats.push(shared_set(kv, seed as u32 * 1000 + left, pages));
                }
            });
        }
        let end = |chats: Vec<WorkingSetId>| {
            crate::store::registry::with_kv_lock(&stores.kv, "test-end", |kv| {
                for ws in chats {
                    kv.release_working_set(ws, kv.retired_through());
                }
            });
        };
        end(gone);
        let early = 1 + rng.next(chats.len() as u64 - 1) as usize;
        let last = chats.split_off(early);
        end(chats);
        let idle = ROOM * LIST - own;
        let asks = match rng.next(3) {
            // Four chunks and the 47 pages of a chat of 700 words, with cache
            // alone on the device.
            _ if field => Asks::Restore { kv: 47, chunks: 4 },
            0 => Asks::Pages(1 + rng.next(u64::from(idle)) as u32),
            1 => Asks::Record,
            _ => {
                let kv = rng.next(u64::from(idle / 2)) as u32;
                let most = ROOM - (own + kv).div_ceil(LIST) - 1;
                Asks::Restore {
                    kv,
                    chunks: 1 + rng.next(u64::from(most)) as u32,
                }
            }
        };
        let mut ask: Option<Ask<'_>> = None;
        match asks {
            Asks::Pages(n) => {
                asked[0] += 1;
                ask = Some(Box::pin(planner.acquire(pid, pid, pages(n))));
            }
            Asks::Record => {
                asked[1] += 1;
                ask = Some(Box::pin(planner.acquire(pid, pid, one_record())));
            }
            Asks::Restore { kv, chunks } => {
                asked[2] += 1;
                planner.with_inner(|inner| {
                    let proc = inner.procs.get_mut(&pid).unwrap();
                    proc.state = Residency::Evicted;
                    // Its bind asks them one by one, in runs of one, or both.
                    let singles = match seed % 3 {
                        0 => chunks,
                        1 => 0,
                        _ => chunks / 2,
                    };
                    proc.bind_room = Some(PendingBind {
                        singles,
                        run: 1,
                        pieces: chunks - singles,
                        pages: chunks * LIST,
                    });
                    inner.enqueue(pid, WaitKind::Restore { demand: pages(kv) });
                });
            }
        }
        // It looks while the last chats still hold theirs.
        let first = ask.as_mut().and_then(|ask| ask.as_mut().now_or_never());
        let mut got = first.map(|got| got.unwrap_or_else(|why| panic!("seed {seed}: {why}")));
        planner.plan();
        end(last);
        planner.pages_freed();
        let mut served = got.is_some();
        for _ in 0..4 * PASSES {
            if served {
                break;
            }
            match &mut ask {
                Some(ask) => {
                    got = (ask.as_mut().now_or_never()).map(|got| {
                        got.unwrap_or_else(|why| panic!("seed {seed}: {asks:?} refused: {why}"))
                    });
                    served = got.is_some();
                }
                None => {
                    served = planner
                        .stats
                        .restores
                        .load(std::sync::atomic::Ordering::Relaxed)
                        > 0;
                }
            }
            tokio::task::yield_now().await;
            planner.tick();
        }
        assert!(
            served,
            "seed {seed}: {asks:?} beside {own} pages of its own; {}; {}; {}",
            head_end(&planner),
            planner.store_holders(),
            port.chunk_census(1),
        );
        // No more cache goes than it takes, but for a set's rest and the
        // chunks its pages leave half full.
        let left = crate::store::registry::with_kv_lock(&stores.kv, "test-left", |kv| {
            kv.reclaimable_cache_pages_now()
        });
        let need = match asks {
            Asks::Pages(n) => n,
            Asks::Record => 2 * LIST,
            Asks::Restore { kv, chunks } => kv + chunks * LIST,
        };
        assert!(
            left + need + 3 * LIST >= cached,
            "seed {seed}: {asks:?}: {left} of {cached} pages of cache left"
        );
        drop(got);
    }
    assert!(asked.iter().all(|&n| n > 50), "{asked:?}");
}

/// A chat holds a few pages in every chunk and the rest is cache; another's
/// bind asks single chunks, or its restore does, a fire in flight or none.
///
/// A bind is served at once, and a restore once things are quiet, however
/// quiet comes (here its fire is found stalled, and nothing lands), though
/// a pass before found no cache it could let go. What goes beside pages held
/// in every chunk is what the ask takes and three chunks more at most, and
/// twice that where chunks hold cache alone; where the pool packs nothing,
/// only what frees whole chunks.
#[tokio::test(flavor = "current_thread")]
async fn cache_goes_beside_a_running_chat_only_for_the_chunks_it_makes() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    for seed in 0..160u64 {
        let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        let (flying, restore, packs) = (seed & 1 == 0, seed & 2 == 0, seed & 12 != 0);
        let tracker = Arc::new(VmTracker::new(64));
        let model = budgeted_model(&tracker, None);
        let port = Arc::new(RegistryPool::new(model, 0, true).with_vm_swap_pages(4096));
        tracker.on_capacity(stated(ROOM));
        let stores = get(model, 0);
        if packs {
            (stores.shared.as_ref().unwrap().lock().unwrap()).shard_packs_records();
        }
        let planner = Arc::new(ResidencyPlanner::new(port.clone() as Arc<dyn PoolPort>));
        let (runs, residency) = process(&planner);
        let (pid, _own) = process(&planner);
        let mut chats = Vec::new();
        for at in 0..ROOM {
            // (the first seeds: two pages in each)
            let held = if seed < 16 { 2 } else { rng.next(5) as u32 };
            crate::store::registry::with_kv_lock(&stores.kv, "test-fill", |kv| {
                if held > 0 {
                    let ws = kv_set_in(kv, u64::from(held));
                    residency.lock().unwrap().kv_working_sets.insert(
                        (model, 0, ws),
                        crate::store::kv::working_set::KvSuspendHandle::detached(),
                    );
                }
                chats.push(shared_set(kv, seed as u32 * 100 + at, LIST - held));
            });
        }
        crate::store::registry::with_kv_lock(&stores.kv, "test-end", |kv| {
            for ws in chats {
                kv.release_working_set(ws, kv.retired_through());
            }
        });
        let idle = || {
            crate::store::registry::with_kv_lock(&stores.kv, "test-left", |kv| {
                kv.reclaimable_cache_pages_now()
            })
        };
        let before = idle();
        let chunks = 1 + rng.next(6) as u32;
        let _fire = flying.then(|| planner.fire_in_flight(runs));
        let mut bind = None;
        if restore {
            planner.with_inner(|inner| {
                let proc = inner.procs.get_mut(&pid).unwrap();
                proc.state = Residency::Evicted;
                proc.bind_room = Some(PendingBind {
                    singles: chunks,
                    run: 1,
                    pieces: 0,
                    pages: chunks * LIST,
                });
                inner.enqueue(pid, WaitKind::Restore { demand: pages(0) });
            });
        } else {
            let mut waits = Box::pin(planner.wait_bind_room(pid, 1, 0, chunks));
            // (it may plan as it queues)
            let _ = waits.as_mut().now_or_never();
            bind = Some(waits);
        }
        planner.plan();
        let at = format!(
            "seed {seed}: {chunks} chunks, flying {flying}, restore {restore}, packs {packs}"
        );
        // A chat's cache goes entire: where a chunk held nothing else, over
        // the chunks beside it that it lies in too.
        let most = (if seed < 16 { chunks } else { 2 * chunks } + 3) * LIST;
        let gone = before - idle();
        let freed = port.free_chunks();
        if !packs || flying && restore {
            assert!(
                gone <= freed * 3 * LIST,
                "{at}: {gone} pages for {freed} chunks"
            );
        }
        assert!(gone <= most, "{at}: {gone} of {before} gone");
        if packs && (!restore || !flying) {
            assert!(
                freed >= chunks,
                "{at}: {freed} free; {}",
                head_end(&planner)
            );
        }
        if !packs || !restore || !flying {
            drop(bind);
            continue;
        }
        // Its fire found stalled: a poke, and no more.
        planner.with_inner(|inner| {
            let stalled = super::super::in_flight::FIRE_PROGRESS;
            inner.procs.get_mut(&runs).unwrap().fired_at -= stalled;
        });
        planner.note_lapsed_fires();
        planner.plan();
        let gone = before - idle();
        let freed = port.free_chunks();
        assert!(
            freed >= chunks,
            "{at}, quiet: {freed} free; {}",
            head_end(&planner)
        );
        assert!(gone <= most, "{at}, quiet: {gone} of {before} gone");
    }
}

/// A pool whose every chunk holds `held(chunk)` pages of a running chat, a
/// fire of it in flight, and cache beside them.
struct Beside {
    planner: Arc<ResidencyPlanner>,
    model: usize,
    pid: ProcessId,
    _fire: crate::planner::FireInFlight,
    _held: [Arc<Mutex<ProcessResidency>>; 2],
}

fn beside_a_running_chat(packs: bool, held: impl Fn(u32) -> u32) -> Beside {
    let tracker = Arc::new(VmTracker::new(64));
    let model = budgeted_model(&tracker, None);
    let port = Arc::new(RegistryPool::new(model, 0, true).with_vm_swap_pages(4096));
    tracker.on_capacity(stated(ROOM));
    let stores = get(model, 0);
    if packs {
        (stores.shared.as_ref().unwrap().lock().unwrap()).shard_packs_records();
    }
    let planner = Arc::new(ResidencyPlanner::new(port as Arc<dyn PoolPort>));
    let (runs, residency) = process(&planner);
    let (pid, own) = process(&planner);
    crate::store::registry::with_kv_lock(&stores.kv, "test-fill", |kv| {
        let mut chats = Vec::new();
        for at in 0..ROOM {
            let held = held(at);
            if held > 0 {
                let ws = kv_set_in(kv, u64::from(held));
                residency.lock().unwrap().kv_working_sets.insert(
                    (model, 0, ws),
                    crate::store::kv::working_set::KvSuspendHandle::detached(),
                );
            }
            if held < LIST {
                chats.push(shared_set(kv, 5000 + at, LIST - held));
            }
        }
        for ws in chats {
            kv.release_working_set(ws, kv.retired_through());
        }
    });
    Beside {
        _fire: planner.fire_in_flight(runs),
        planner,
        model,
        pid,
        _held: [residency, own],
    }
}

impl Beside {
    fn idle(&self) -> u32 {
        let stores = get(self.model, 0);
        crate::store::registry::with_kv_lock(&stores.kv, "test-left", |kv| {
            kv.reclaimable_cache_pages_now()
        })
    }
}

/// Every third chunk is a running chat's, the others cache alone: a bind of
/// two adjacent chunks and five more takes seven chunks of cache and no more,
/// on a pool that packs and on one that does not.
#[tokio::test(flavor = "current_thread")]
async fn cache_goes_by_the_chunks_it_lies_in() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    for packs in [true, false] {
        let pool = beside_a_running_chat(packs, |at| if at % 3 == 2 { LIST } else { 0 });
        let before = pool.idle();
        let mut waits = std::pin::pin!(pool.planner.wait_bind_room(pool.pid, 2, 1, 5));
        assert!(matches!(
            waits.as_mut().now_or_never(),
            Some(Ok(crate::planner::BindRoomWait::Served))
        ));
        assert_eq!(before - pool.idle(), 7 * LIST, "packs {packs}");
    }
}

/// A bind of adjacent chunks beside a running chat whose pages leave fewer
/// chunks than it asks, were all cache gone: the cache stays, that beside
/// them and that alone in its chunks.
#[tokio::test(flavor = "current_thread")]
async fn cache_stays_where_all_of_it_makes_too_few_chunks() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    // 14 chunks' worth of 24 held, in every chunk or in all but four: 12 are
    // asked, and there are 10.
    let spreads: [fn(u32) -> u32; 2] = [
        |_| 9,
        |at| match at {
            0..4 => 0,
            4..10 => LIST / 2,
            _ => LIST - 4,
        },
    ];
    for (at, held) in spreads.into_iter().enumerate() {
        let pool = beside_a_running_chat(true, held);
        let before = pool.idle();
        let mut waits = std::pin::pin!(pool.planner.wait_bind_room(pool.pid, 12, 1, 0));
        assert!(waits.as_mut().now_or_never().is_none());
        pool.planner.plan();
        assert!(waits.as_mut().now_or_never().is_none(), "no room for it");
        assert_eq!(pool.idle(), before, "spread {at}: cache let go for nothing");
    }
}

/// On a pool that packs nothing, a resident's pages and idle cache share every
/// chunk. Moving the resident alone empties none, nor does letting the cache
/// go: a bind of adjacent chunks gets both, and never waits with nothing in
/// flight.
#[tokio::test(flavor = "current_thread")]
async fn a_bind_gets_chunks_a_resident_and_idle_cache_share() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let tracker = Arc::new(VmTracker::new(64));
    let model = budgeted_model(&tracker, None);
    let port = Arc::new(RegistryPool::new(model, 0, true).with_vm_swap_pages(4096));
    tracker.on_capacity(stated(8));
    let planner = Arc::new(ResidencyPlanner::new(port as Arc<dyn PoolPort>));
    // The elder asks: a later one puts no earlier one out.
    let (pid, _own) = process(&planner);
    let (other, residency) = process(&planner);
    let stores = get(model, 0);
    crate::store::registry::with_kv_lock(&stores.kv, "test-fill", |kv| {
        for chunk in 0..8 {
            let ws = kv_set_in(kv, u64::from(LIST / 2));
            residency.lock().unwrap().kv_working_sets.insert(
                (model, 0, ws),
                crate::store::kv::working_set::KvSuspendHandle::detached(),
            );
            let idle = shared_set(kv, 7000 + chunk, LIST / 2);
            kv.release_working_set(idle, kv.retired_through());
        }
    });
    // (it has run: one that never did is no victim yet)
    drop(planner.fire_in_flight(other));
    let mut waits = std::pin::pin!(planner.wait_bind_room(pid, 3, 1, 0));
    for _ in 0..PASSES {
        if let Some(got) = waits.as_mut().now_or_never() {
            assert!(matches!(got, Ok(crate::planner::BindRoomWait::Served)));
            return;
        }
        planner.tick();
        for _ in 0..4 {
            tokio::task::yield_now().await;
        }
    }
    panic!("it waits for good; {}", head_end(&planner));
}
