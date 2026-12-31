//! What of idle cache goes for a head short of room.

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
