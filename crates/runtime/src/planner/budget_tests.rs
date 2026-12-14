//! A head the device budget holds back. Under a flexible memory mode the
//! shard states a target (`VmTracker::target_capacity_pages`) that bounds
//! what the stores hand out, kv pages and state records alike, while the
//! shared pool's own map counts every chunk past it free. A head short
//! under that target waits on the target, said as such, and the target's
//! move is what plans it again.

use std::pin::Pin;
use std::sync::{Arc, Mutex};

use futures::FutureExt;

use crate::inferlet::process::residency::{ProcessResidency, register_residency};
use crate::store::registry::{EngineStores, get, register_model_with_chunks};
use crate::store::rs::RsUnits;
use crate::store::vm::VmTracker;

use super::error::PlannerError;
use super::grant::Demand;
use super::pool::{PoolPort, RegistryPool};
use super::{Acquired, ProcessId, ResidencyPlanner};

/// The shared test pool's kv list slots a chunk.
const LIST: u32 = 16;

type Ask<'a> = Pin<Box<dyn std::future::Future<Output = Result<Acquired, PlannerError>> + 'a>>;

/// The shard's statement of the budget: `chunks` chunks' worth of kv pages.
fn stated(chunks: u32) -> ::engine::CapacityUpdate {
    ::engine::CapacityUpdate {
        target_capacity_pages: chunks * LIST,
        pinned_pages: 0,
        max_fire_tokens: 0,
        pressure: 0.0,
        host_room: None,
    }
}

/// A model on the shared test pool (a kv list of 16 slots a chunk, a state
/// record of two chunks: three pieces four a chunk, and one), its kv and
/// state stores under `tracker`, as the boot attaches them.
fn budgeted_model(tracker: &Arc<VmTracker>) -> usize {
    // Every segment backed: under a stated budget the shard backs what the
    // budget holds, and the pool's own room is every chunk.
    let mut facts = crate::store::shared::tests::facts();
    facts.segments.committed = facts.segments.max;
    let pool = crate::store::shared::SharedPool::new(&facts, 256).unwrap();
    let shared = Arc::new(Mutex::new(pool));
    let engines = [EngineStores {
        shared: Some(shared),
        ..EngineStores::default()
    }];
    let model = register_model_with_chunks(16, &engines);
    let stores = get(model, 0);
    crate::store::registry::with_kv_lock(&stores.kv, "test-attach-vm", |kv| {
        kv.attach_vm_tracker(Arc::clone(tracker));
    });
    stores
        .rs
        .lock()
        .unwrap()
        .attach_vm_tracker(Arc::clone(tracker));
    model
}

/// A process seated and admitted, as one that has run.
fn process(planner: &ResidencyPlanner) -> (ProcessId, Arc<Mutex<ProcessResidency>>) {
    let pid = ProcessId::new_v4();
    let residency = Arc::new(Mutex::new(ProcessResidency::default()));
    register_residency(pid, Arc::downgrade(&residency));
    planner.register(pid);
    assert!(planner.admit(pid).now_or_never().is_some(), "seated");
    planner.note_admitted(pid);
    planner.with_inner(|inner| inner.procs.get_mut(&pid).unwrap().seated = true);
    (pid, residency)
}

fn one_record() -> Demand {
    Demand {
        kv_pages: 0,
        rs: RsUnits {
            slots: 1,
            ..RsUnits::default()
        },
    }
}

/// The field's second stall: the budget is seven chunks, kv holds four of
/// them and another process's state record two, so the record store (a
/// record takes two) has none, while the pool's map counts its every other
/// chunk free. The other process is one no move takes (restored for its
/// fire and not fired since) and runs nothing (not admitted yet): with
/// nothing in flight, no move makes room. Returns the pool, the planner,
/// the pages kv holds and a process to ask with.
fn record_short_under_the_budget(
    tracker: &Arc<VmTracker>,
) -> (
    Arc<RegistryPool>,
    Arc<ResidencyPlanner>,
    Vec<crate::store::kv::page_table::PhysicalKvPageId>,
    ProcessId,
) {
    let model = budgeted_model(tracker);
    let port = Arc::new(RegistryPool::new(model, 0, false));
    tracker.on_capacity(stated(7));
    let stores = get(model, 0);
    let state = {
        let mut rs = stores.rs.lock().unwrap();
        let ws = rs.create_working_set(crate::store::rs::RsGeometry {
            state_size: 64,
            buffer_page_tokens: 4,
        });
        let prepared = rs.prepare_group(ws, true, false, None, None, None).unwrap();
        let published = rs.publish_prepared(prepared).unwrap();
        rs.settle(published);
        ws
    };
    let held = port.reserve_device(4 * LIST).expect("four chunks of kv");
    let (rs_free, _) = port.rs_stats();
    assert_eq!(rs_free.slots, 0, "the budget leaves no record");
    assert!(
        port.free_chunks() >= 2,
        "the pool's own map has room for a record: {}",
        port.free_chunks()
    );
    let planner = Arc::new(ResidencyPlanner::new(port.clone() as Arc<dyn PoolPort>));
    let holder = ProcessId::new_v4();
    let residency = Arc::new(Mutex::new(ProcessResidency::default()));
    residency
        .lock()
        .unwrap()
        .rs_working_sets
        .insert((model, 0, state));
    register_residency(holder, Arc::downgrade(&residency));
    planner.register(holder);
    planner.with_inner(|inner| inner.procs.get_mut(&holder).unwrap().unfired = true);
    std::mem::forget(residency);
    let (pid, residency) = process(&planner);
    // Kept for the test's length: the process's residency.
    std::mem::forget(residency);
    (port, planner, held, pid)
}

fn park<'a>(planner: &'a Arc<ResidencyPlanner>, pid: ProcessId, demand: Demand) -> Ask<'a> {
    let mut ask: Ask<'a> = Box::pin(planner.acquire(pid, pid, demand));
    if let Some(early) = ask.as_mut().now_or_never() {
        let said = match early {
            Ok(Acquired::Granted(_)) => "granted".to_owned(),
            Ok(Acquired::Yield) => "yield".to_owned(),
            Ok(Acquired::Requote) => "requote".to_owned(),
            Err(error) => format!("{error}"),
        };
        panic!("short: it waits, not {said}");
    }
    assert!(planner.with_inner(|inner| inner.nothing_in_flight()));
    // The drain task's beats while it waits (none runs here: the test
    // beats): the planner settles on the room as it stands.
    for _ in 0..3 {
        planner.tick();
        assert!(ask.as_mut().now_or_never().is_none(), "still short");
    }
    ask
}

fn head_end(planner: &ResidencyPlanner) -> String {
    planner.with_inner(|inner| {
        let (key, _) = inner.unmet_head().expect("a head waits");
        inner.plan_fields(key).0
    })
}

/// A pressure tick raises the budget by a record's chunks, and the drain
/// task beats: the head is planned on the risen budget and served. Before
/// the fix the planner's generation read no budget, the beat's pass was
/// skipped as settled on the same room, and the head waited for good
/// (the field's endless "no step found").
#[tokio::test(flavor = "current_thread")]
async fn a_head_short_under_the_budget_is_served_once_the_budget_rises() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let tracker = Arc::new(VmTracker::new(64));
    let (port, planner, held, pid) = record_short_under_the_budget(&tracker);
    let mut ask = park(&planner, pid, one_record());

    tracker.on_capacity(stated(9));
    let (rs_free, _) = port.rs_stats();
    assert!(rs_free.slots >= 1, "the risen budget holds the record");
    // The drain task's beat (none runs here: the test beats).
    planner.tick();
    let acquired = ask
        .as_mut()
        .now_or_never()
        .expect("the head is planned on the risen budget and served")
        .expect("granted");
    assert!(matches!(acquired, Acquired::Granted(_)));
    drop(acquired);
    port.release_device(held);
}

/// As the boot wires it, the budget's move itself plans the waiting head:
/// no beat is needed for it.
#[tokio::test(flavor = "current_thread")]
async fn a_budget_move_plans_the_waiting_head() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let tracker = Arc::new(VmTracker::new(64));
    let (port, planner, held, pid) = record_short_under_the_budget(&tracker);
    let moved = Arc::clone(&planner);
    tracker.set_capacity_handler(Arc::new(move |_| moved.budget_moved()));
    let mut ask = park(&planner, pid, one_record());

    tracker.on_capacity(stated(9));
    let acquired = ask
        .as_mut()
        .now_or_never()
        .expect("the budget's move planned the head")
        .expect("granted");
    assert!(matches!(acquired, Acquired::Granted(_)));
    drop(acquired);
    port.release_device(held);
}

/// The wait is said for what it is: on the budget, the policy asked, never
/// "no pick" with the pool's map standing the head (read in the field as a
/// planner bug every five seconds).
#[tokio::test(flavor = "current_thread")]
async fn a_head_short_under_the_budget_waits_on_the_budget() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let tracker = Arc::new(VmTracker::new(64));
    let (port, planner, held, pid) = record_short_under_the_budget(&tracker);
    let ask = park(&planner, pid, one_record());
    let end = head_end(&planner);
    assert!(end.contains("waits on the device budget"), "{end}");
    assert!(planner.head_waits_on_budget());
    drop(ask);
    port.release_device(held);
}

/// The field's first stall: a decode step short of one kv page under the
/// budget, an idle checkpoint's record holding two of the budget's chunks.
/// The checkpoint is idle state: it goes for the page (#1816 reads a
/// shared pool by the kv store's own, which the boot's pool, with no
/// segment walker, never named before it).
#[tokio::test(flavor = "current_thread")]
async fn a_page_short_under_the_budget_takes_an_idle_checkpoints_chunks() {
    use crate::pipeline::fire::rs::{prepare, settle};
    use crate::store::rs::RsGeometry;

    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let tracker = Arc::new(VmTracker::new(64));
    let model = budgeted_model(&tracker);
    tracker.on_capacity(stated(5));
    {
        let stores = get(model, 0);
        let mut rs = stores.rs.lock().unwrap();
        let ws = rs.create_working_set(RsGeometry {
            state_size: 1024,
            buffer_page_tokens: 16,
        });
        let first = prepare(&mut rs, ws, 1).unwrap();
        settle(&mut rs, first.txn);
        assert!(rs.checkpoint(ws, [7; 32], None).unwrap());
        rs.release_working_set(ws);
    }
    let port = Arc::new(RegistryPool::new(model, 0, false));
    let held = port.reserve_device_up_to(u32::MAX);
    assert!(port.reserve_device(1).is_none(), "the budget is spent");
    let planner = Arc::new(ResidencyPlanner::new(port.clone() as Arc<dyn PoolPort>));
    let (pid, _residency) = process(&planner);
    let mut ask: Ask<'_> = Box::pin(planner.acquire(
        pid,
        pid,
        Demand {
            kv_pages: 1,
            rs: RsUnits::default(),
        },
    ));
    let acquired = ask
        .as_mut()
        .now_or_never()
        .expect("the checkpoint's chunks give the page")
        .expect("granted");
    assert!(matches!(acquired, Acquired::Granted(_)));
    drop(acquired);
    port.release_device(held);
}

/// The stopped request: its process ends (the client's stop terminates it:
/// its task is aborted, its ask dropped, and it leaves the planner). Its
/// queued ask goes with it, and the one behind it heads the queue and is
/// served once room comes.
#[tokio::test(flavor = "current_thread")]
async fn a_stopped_requests_queued_ask_is_withdrawn() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let tracker = Arc::new(VmTracker::new(64));
    let (port, planner, held, stopped) = record_short_under_the_budget(&tracker);
    let (next, _residency) = process(&planner);
    let stopped_ask = park(&planner, stopped, one_record());
    let mut next_ask = park(&planner, next, one_record());
    assert_eq!(
        planner.with_inner(|inner| inner.unmet_head().map(|(_, waiter)| waiter.pid)),
        Some(stopped),
        "the older ask heads the queue"
    );

    // The stop: the task aborted (its ask dropped), then the process leaves.
    drop(stopped_ask);
    planner.unregister(stopped);
    assert!(
        planner.with_inner(|inner| inner.queue.values().all(|waiter| waiter.pid != stopped)),
        "the stopped request's ask is withdrawn"
    );
    assert_eq!(
        planner.with_inner(|inner| inner.unmet_head().map(|(_, waiter)| waiter.pid)),
        Some(next),
        "the next ask heads the queue"
    );

    tracker.on_capacity(stated(9));
    planner.tick();
    let acquired = next_ask
        .as_mut()
        .now_or_never()
        .expect("the next ask is served on the risen budget")
        .expect("granted");
    assert!(matches!(acquired, Acquired::Granted(_)));
    drop(acquired);
    port.release_device(held);
}

/// The process leaves while its ask still waits (no abort reached it yet):
/// its ask ends, cancelled, rather than waiting on.
#[tokio::test(flavor = "current_thread")]
async fn a_departed_processs_waiting_ask_ends_cancelled() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let tracker = Arc::new(VmTracker::new(64));
    let (port, planner, held, pid) = record_short_under_the_budget(&tracker);
    let mut ask = park(&planner, pid, one_record());
    planner.unregister(pid);
    let ended = ask
        .as_mut()
        .now_or_never()
        .expect("its ask ends as it leaves");
    assert!(
        matches!(ended, Err(PlannerError::Cancelled)),
        "{:?}",
        ended.err()
    );
    assert!(planner.with_inner(|inner| inner.queue.is_empty()));
    port.release_device(held);
}

/// A process holding `pages` kv pages of its own (a working set its
/// residency names), registered and admitted.
fn kv_holder(
    planner: &ResidencyPlanner,
    model: usize,
    pages: u64,
) -> (ProcessId, Arc<Mutex<ProcessResidency>>) {
    use crate::store::kv::working_set::KvSuspendHandle;
    use crate::store::kv::write::PageCommit;

    let stores = get(model, 0);
    let ws = crate::store::registry::with_kv_lock(&stores.kv, "test-holder", |kv| {
        let ws = kv.create_working_set();
        kv.reserve(ws, pages).unwrap();
        let indexes: Vec<u64> = (0..pages).collect();
        let need = kv.write_demand(ws, &indexes).unwrap();
        let mut granted = kv.reserve_device_pages(need).expect("under the budget");
        let prepared = kv
            .prepare_write_reserved(ws, &indexes, &mut granted)
            .unwrap();
        let commits: Vec<PageCommit> = (0..pages)
            .map(|_| PageCommit {
                token_hashes: Vec::new(),
                page_hash: None,
            })
            .collect();
        let published = kv.publish_prepared(prepared, &commits).unwrap();
        kv.settle(published);
        ws
    });
    let pid = ProcessId::new_v4();
    let residency = Arc::new(Mutex::new(ProcessResidency::default()));
    residency
        .lock()
        .unwrap()
        .kv_working_sets
        .insert((model, 0, ws), KvSuspendHandle::detached());
    register_residency(pid, Arc::downgrade(&residency));
    planner.register(pid);
    assert!(planner.admit(pid).now_or_never().is_some(), "seated");
    planner.note_admitted(pid);
    planner.with_inner(|inner| inner.procs.get_mut(&pid).unwrap().seated = true);
    (pid, residency)
}

/// The budget stays where it is. The head asks a record (two chunks); the
/// budget leaves one empty, and a queued holder's kv fills the rest. The
/// pool past the budget has many chunks, which are no room. Room is made
/// under the budget: the holder's chunks are emptied (its kv moved off the
/// device, the shard's own move), and the head is served with no rise. A
/// waiting head with a holder to move never waits on the budget: the
/// victim set reads the state it lacks as kv pages to move.
#[tokio::test(flavor = "current_thread")]
async fn a_head_short_under_a_fixed_budget_is_served_by_emptying_chunks_it_covers() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let tracker = Arc::new(VmTracker::new(64));
    let model = budgeted_model(&tracker);
    let port = Arc::new(RegistryPool::new(model, 0, true).with_vm_swap_pages(4096));
    tracker.on_capacity(stated(5));
    let planner = Arc::new(ResidencyPlanner::new(port.clone() as Arc<dyn PoolPort>));
    let (head, _head_residency) = process(&planner);
    let (holder, _holder_residency) = kv_holder(&planner, model, u64::from(4 * LIST));
    assert_eq!(port.budget_free_chunks(), Some(1), "one chunk left");
    let (rs_free, _) = port.rs_stats();
    assert_eq!(rs_free.slots, 0, "the budget leaves no record");
    assert!(port.free_chunks() >= 2, "the pool past it has room");

    let mut ask: Ask<'_> = Box::pin(planner.acquire(head, head, one_record()));
    // The holder waits in the queue behind the head: no fire of its is on
    // its way, and its chunks are the budget's room.
    let mut holder_ask: Ask<'_> = Box::pin(planner.acquire(
        holder,
        holder,
        Demand {
            kv_pages: 1,
            rs: RsUnits::default(),
        },
    ));
    let mut served = None;
    let mut holder_done = false;
    for _ in 0..64 {
        if let Some(acquired) = ask.as_mut().now_or_never() {
            served = Some(acquired);
            break;
        }
        if !holder_done {
            holder_done = holder_ask.as_mut().now_or_never().is_some();
        }
        tokio::task::yield_now().await;
        planner.tick();
    }
    let end = head_end(&planner);
    let acquired = served
        .unwrap_or_else(|| panic!("served under the fixed budget; the head's plan: {end}"))
        .expect("granted");
    assert!(matches!(acquired, Acquired::Granted(_)));
    assert_eq!(
        tracker.target_capacity_pages(),
        5 * LIST,
        "the budget never moved"
    );
}

/// A lone lane under the budget: no other process holds anything, and the
/// stores under the budget count the chunks kv holds as state out. Its ask
/// is not refused as "state pool starved" (this process alone holds what
/// the pool holds): it waits on the budget, and is served as it rises.
#[tokio::test(flavor = "current_thread")]
async fn a_lone_lane_under_the_budget_is_not_failed_as_starved() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let tracker = Arc::new(VmTracker::new(64));
    let model = budgeted_model(&tracker);
    let port = Arc::new(RegistryPool::new(model, 0, false));
    tracker.on_capacity(stated(5));
    let held = port.reserve_device(4 * LIST).expect("four chunks of kv");
    let planner = Arc::new(ResidencyPlanner::new(port.clone() as Arc<dyn PoolPort>));
    let (pid, _residency) = process(&planner);
    let mut ask = park(&planner, pid, one_record());
    let end = head_end(&planner);
    assert!(end.contains("waits on the device budget"), "{end}");

    tracker.on_capacity(stated(7));
    planner.tick();
    let acquired = ask
        .as_mut()
        .now_or_never()
        .expect("served on the risen budget")
        .expect("granted");
    assert!(matches!(acquired, Acquired::Granted(_)));
    drop(acquired);
    port.release_device(held);
}
