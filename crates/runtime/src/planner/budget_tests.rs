//! The device budget a flexible memory mode states
//! (`VmTracker::target_capacity_pages`), and progress under it.
//!
//! One figure bounds the shared pool: its room ([`SlotPool::headroom`]) is
//! what the budget leaves, so every take (kv pages, records, buffers, runs)
//! and every read of the room (the planner's free chunks and map) go by it.
//! A budget's move is told as room given back is. A head no step can serve
//! is never left waiting with nothing in flight: idle cache and checkpoints
//! go, else it fails by name.
//!
//! [`SlotPool::headroom`]: crate::store::slots::SlotPool::headroom

use std::pin::Pin;
use std::sync::{Arc, Mutex};

use futures::FutureExt;

use crate::inferlet::process::residency::{ProcessResidency, register_residency};
use crate::rt::test_clock;
use crate::store::registry::{EngineStores, get, register_model_with_chunks};
use crate::store::rs::RsUnits;
use crate::store::vm::VmTracker;

use super::error::{PlannerError, StarveCause};
use super::grant::Demand;
use super::pool::{PoolPort, RegistryPool};
use super::{Acquired, ProcessId, ResidencyPlanner};

mod paused_restore;
mod regressions;
#[path = "stall_limit_tests.rs"]
mod stall_limit_tests;

/// The shared test pool's kv list slots a chunk.
const LIST: u32 = 16;

/// The tokens a kv page holds in the model [`budgeted_model`] registers.
const PAGE_TOKENS: u32 = 16;

/// Planner passes (the drain task's beats) a head is given to be served or
/// to fail: a stall is found, its forced pass runs, it is found again and
/// ended, each a pass.
const PASSES: usize = 8;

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

/// A model on the shared test pool (a kv list of 16 slots a chunk), its kv
/// and state stores under `tracker`, as the boot attaches them. A state
/// record is two chunks (three pieces four a chunk, and one), or with
/// `record` its first part's pieces a chunk each: `record + 1` chunks.
fn budgeted_model(tracker: &Arc<VmTracker>, record: Option<u32>) -> usize {
    let mut facts = crate::store::shared::tests::facts();
    // Every segment backed: under a stated budget the shard backs what the
    // budget holds, and the pool's own room is every chunk.
    facts.segments.committed = facts.segments.max;
    if let Some(pieces) = record {
        let gdn = &mut facts.shapes[1];
        gdn.kind = ::engine::chunk::SlotKind::Fixed { pieces };
        gdn.slot_bytes = facts.chunk_bytes;
        gdn.slots_per_chunk = 1;
        facts.validate().unwrap();
    }
    let pool = crate::store::shared::SharedPool::new(&facts, 256).unwrap();
    let shared = Arc::new(Mutex::new(pool));
    let engines = [EngineStores {
        shared: Some(shared),
        ..EngineStores::default()
    }];
    let model = register_model_with_chunks(PAGE_TOKENS, &engines);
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
    admitted(planner, pid);
    (pid, residency)
}

fn admitted(planner: &ResidencyPlanner, pid: ProcessId) {
    planner.register(pid);
    assert!(planner.admit(pid).now_or_never().is_some(), "seated");
    planner.note_admitted(pid);
    planner.with_inner(|inner| inner.procs.get_mut(&pid).unwrap().seated = true);
}

/// A working set of `pages` kv pages written and settled, under the budget.
fn kv_set(model: usize, pages: u64) -> crate::store::kv::page_table::WorkingSetId {
    use crate::store::kv::write::PageCommit;
    let stores = get(model, 0);
    crate::store::registry::with_kv_lock(&stores.kv, "test-holder", |kv| {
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
    })
}

/// A process holding `pages` kv pages of its own (a working set its
/// residency names), registered and admitted.
fn kv_holder(
    planner: &ResidencyPlanner,
    model: usize,
    pages: u64,
) -> (ProcessId, Arc<Mutex<ProcessResidency>>) {
    use crate::store::kv::working_set::KvSuspendHandle;
    let ws = kv_set(model, pages);
    let pid = ProcessId::new_v4();
    let residency = Arc::new(Mutex::new(ProcessResidency::default()));
    residency
        .lock()
        .unwrap()
        .kv_working_sets
        .insert((model, 0, ws), KvSuspendHandle::detached());
    register_residency(pid, Arc::downgrade(&residency));
    admitted(planner, pid);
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

fn pages(kv_pages: u32) -> Demand {
    Demand {
        kv_pages,
        rs: RsUnits::default(),
    }
}

fn said(acquired: &Result<Acquired, PlannerError>) -> String {
    match acquired {
        Ok(Acquired::Granted(_)) => "granted".to_owned(),
        Ok(Acquired::Yield) => "yield".to_owned(),
        Ok(Acquired::Requote) => "requote".to_owned(),
        Err(error) => format!("{error}"),
    }
}

/// Asks, and polls once: the ask waits.
fn ask<'a>(planner: &'a Arc<ResidencyPlanner>, pid: ProcessId, demand: Demand) -> Ask<'a> {
    let mut ask: Ask<'a> = Box::pin(planner.acquire(pid, pid, demand));
    if let Some(early) = ask.as_mut().now_or_never() {
        panic!("short: it waits, not {}", said(&early));
    }
    ask
}

/// Beats the planner up to `passes` times (the drain task's beats; none
/// runs here), polling `ask` between: what it came to, if anything.
async fn beat(
    planner: &Arc<ResidencyPlanner>,
    ask: &mut Ask<'_>,
    passes: usize,
) -> Option<Result<Acquired, PlannerError>> {
    for _ in 0..passes {
        if let Some(done) = ask.as_mut().now_or_never() {
            return Some(done);
        }
        tokio::task::yield_now().await;
        planner.tick();
    }
    ask.as_mut().now_or_never()
}

async fn beat_after_stall(
    planner: &Arc<ResidencyPlanner>,
    ask: &mut Ask<'_>,
) -> Option<Result<Acquired, PlannerError>> {
    if let Some(done) = ask.as_mut().now_or_never() {
        return Some(done);
    }
    test_clock::start();
    test_clock::advance(super::plan::STALL_LIMIT);
    let ended = beat(planner, ask, PASSES).await;
    test_clock::stop();
    ended
}

fn head_end(planner: &ResidencyPlanner) -> String {
    planner.with_inner(|inner| {
        inner
            .unmet_head()
            .map_or_else(|| "no head".to_owned(), |(key, _)| inner.plan_fields(key).0)
    })
}

/// One source of truth: what the planner reads as the device's room is
/// what the stores hand out under the budget, and both move with it. Before,
/// the planner read the pool past the budget (every chunk the budget left
/// out counted free) while the stores refused: "the head fits" and "the
/// store refuses" disagreed, the field's endless "no step found".
#[tokio::test(flavor = "current_thread")]
async fn the_planner_reads_the_room_the_stores_hand_out() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let tracker = Arc::new(VmTracker::new(64));
    let model = budgeted_model(&tracker, None);
    let port = Arc::new(RegistryPool::new(model, 0, false));
    tracker.on_capacity(stated(5));
    let held = port.reserve_device(4 * LIST).expect("four chunks of kv");
    assert_eq!(port.free_chunks(), 1, "the budget leaves one chunk");
    assert_eq!(
        port.chunk_occupants(&[]).headroom,
        Some(1),
        "the map's room is the budget's"
    );
    let (rs_free, _) = port.rs_stats();
    assert_eq!(rs_free.slots, 0, "a record takes two: none fits");
    assert!(port.reserve_device(LIST + 1).is_none(), "past the budget");

    tracker.on_capacity(stated(7));
    assert_eq!(port.free_chunks(), 3, "the risen budget leaves three");
    let (rs_free, _) = port.rs_stats();
    assert_eq!(rs_free.slots, 2, "two records pack in three");
    port.release_device(held);
}

/// Every way state takes chunks is bound by the budget, not only the kv
/// and record stores' takes: a run of slots, whole-chunk runs, a raw take.
/// Before, those went by the pool past the budget and opened chunks the
/// shard's budget does not hold (its "chunks exhausted" refusal of a
/// speculative submit's binds).
#[tokio::test(flavor = "current_thread")]
async fn every_take_of_the_pool_is_bound_by_the_budget() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let tracker = Arc::new(VmTracker::new(64));
    let model = budgeted_model(&tracker, None);
    let port = Arc::new(RegistryPool::new(model, 0, false));
    tracker.on_capacity(stated(5));
    let held = port.reserve_device(4 * LIST).expect("four chunks of kv");
    let shared = get(model, 0).shared.clone().unwrap();
    let mut pool = shared.lock().unwrap();
    let list = pool.list().unwrap().pool;
    assert!(
        pool.take_refs(list, u64::from(2 * LIST)).is_none(),
        "two chunks of slots past a budget of one"
    );
    assert!(
        pool.take_chunk_runs(list, 2, 1).is_err(),
        "a run of two chunks past a budget of one"
    );
    assert!(pool.take_chunk_runs(list, 1, 1).is_ok(), "one chunk fits");
    assert!(pool.take_run(list, 1).is_err(), "and then none");
    drop(pool);
    port.release_device(held);
}

/// The budget's rise alone plans the waiting head: no beat, no tick. Its
/// move is told as room given back is (a count the planner reads, and the
/// room signal that wakes it). Before, nothing told it: the head waited
/// on a pass the planner skipped as settled on the same room.
#[tokio::test(flavor = "current_thread")]
async fn a_budget_rise_alone_serves_the_waiting_head() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let tracker = Arc::new(VmTracker::new(64));
    let model = budgeted_model(&tracker, None);
    let (port, planner, _firing, fire) = firing_under_the_budget(&tracker, model);
    let (pid, _residency) = process(&planner);
    let mut ask = ask(&planner, pid, one_record());

    tracker.on_capacity(stated(7));
    let acquired = ask
        .as_mut()
        .now_or_never()
        .expect("the budget's rise planned the head")
        .expect("granted");
    assert!(matches!(acquired, Acquired::Granted(_)));
    drop(acquired);
    drop(fire);
    drop(port);
}

/// A budget of five chunks, four held by a process's kv while its fire is
/// in flight: a head asking a record (two chunks) waits on that fire, not
/// failed (something is in flight).
#[allow(clippy::type_complexity)]
fn firing_under_the_budget(
    tracker: &Arc<VmTracker>,
    model: usize,
) -> (
    Arc<RegistryPool>,
    Arc<ResidencyPlanner>,
    (ProcessId, Arc<Mutex<ProcessResidency>>),
    super::in_flight::FireInFlight,
) {
    let port = Arc::new(RegistryPool::new(model, 0, true).with_vm_swap_pages(4096));
    tracker.on_capacity(stated(5));
    let planner = Arc::new(ResidencyPlanner::new(port.clone() as Arc<dyn PoolPort>));
    let firing = kv_holder(&planner, model, u64::from(4 * LIST));
    let fire = planner.fire_in_flight(firing.0);
    assert_eq!(port.free_chunks(), 1);
    (port, planner, firing, fire)
}

/// The field's second stall, its shape: one lane, its records 28 chunks,
/// its own kv filling the budget, no other process, the budget fixed. No
/// move serves it (it alone holds the room, and its kv is what it runs
/// on). It ends by name within a bounded number of passes, its client
/// told why; it never waits with nothing in flight. Before, it waited for
/// good ("no pick: the policy is asked", said every five seconds).
#[tokio::test(flavor = "current_thread")]
async fn a_lone_lane_the_fixed_budget_cannot_serve_fails_by_name_within_bounded_passes() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let tracker = Arc::new(VmTracker::new(64));
    let model = budgeted_model(&tracker, Some(27));
    let port = Arc::new(RegistryPool::new(model, 0, true).with_vm_swap_pages(4096));
    tracker.on_capacity(stated(40));
    let planner = Arc::new(ResidencyPlanner::new(port.clone() as Arc<dyn PoolPort>));
    let (pid, _residency) = kv_holder(&planner, model, u64::from(38 * LIST));
    assert_eq!(port.free_chunks(), 2, "the budget leaves two chunks");

    let mut ask: Ask<'_> = Box::pin(planner.acquire(pid, pid, one_record()));
    let ended = beat_after_stall(&planner, &mut ask)
        .await
        .unwrap_or_else(|| panic!("ended within {PASSES} passes; plan: {}", head_end(&planner)));
    match ended {
        Err(PlannerError::Starved {
            cause: StarveCause::CannotFreeRoom,
            ..
        }) => {}
        other => panic!(
            "failed by name as the pool's sole holder, not {}",
            said(&other)
        ),
    }
    assert!(planner.with_inner(|inner| inner.unmet_head().is_none()));
    assert_eq!(
        tracker.target_capacity_pages(),
        Some(40 * LIST),
        "the budget never moved"
    );
}

/// The field's shape with its lane's own state beside: one lane holding a
/// state record (28 chunks) of a set it still runs, a checkpoint of that
/// set kept, and kv; it asks a second record the fixed budget cannot hold
/// beside the first. The checkpoint shares the live set's rows: letting it
/// go frees nothing. Its keeping read as cache the policy could still let
/// go, the head waited on the policy for good; the planner lets it go
/// itself, finds nothing freed, and the head fails by name.
#[tokio::test(flavor = "current_thread")]
async fn a_lone_lane_whose_checkpoint_frees_nothing_fails_by_name_within_bounded_passes() {
    use crate::pipeline::fire::rs::{prepare, settle};
    use crate::store::rs::RsGeometry;

    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let tracker = Arc::new(VmTracker::new(64));
    let model = budgeted_model(&tracker, Some(27));
    let port = Arc::new(RegistryPool::new(model, 0, true).with_vm_swap_pages(4096));
    tracker.on_capacity(stated(40));
    let planner = Arc::new(ResidencyPlanner::new(port.clone() as Arc<dyn PoolPort>));
    let (pid, residency) = kv_holder(&planner, model, u64::from(10 * LIST));
    let state = {
        let stores = get(model, 0);
        let mut rs = stores.rs.lock().unwrap();
        let ws = rs.create_working_set(RsGeometry {
            state_size: 1024,
            buffer_page_tokens: 16,
        });
        let first = prepare(&mut rs, ws, 1).unwrap();
        settle(&mut rs, first.txn);
        assert!(rs.checkpoint(ws, [9; 32], None).unwrap());
        ws
    };
    residency
        .lock()
        .unwrap()
        .rs_working_sets
        .insert((model, 0, state));

    let mut ask: Ask<'_> = Box::pin(planner.acquire(pid, pid, one_record()));
    let mut ended = None;
    for _ in 0..2 {
        ended = beat_after_stall(&planner, &mut ask).await;
        if !matches!(ended, Some(Ok(Acquired::Requote))) {
            break;
        }
        ask = Box::pin(planner.acquire(pid, pid, one_record()));
    }
    let ended = ended
        .unwrap_or_else(|| panic!("ended within {PASSES} passes; plan: {}", head_end(&planner)));
    match ended {
        Err(PlannerError::Starved {
            cause: StarveCause::CannotFreeRoom,
            ..
        }) => {}
        other => panic!(
            "failed by name as the pool's sole holder, not {}",
            said(&other)
        ),
    }
}

/// The same lane, its budget's room held by an idle checkpoint beside its
/// kv: the checkpoint is what goes (the first choice, room made from what
/// the lane itself holds idle), and the record is served under the fixed
/// budget.
#[tokio::test(flavor = "current_thread")]
async fn a_lone_lane_short_under_a_fixed_budget_is_served_by_its_idle_checkpoint() {
    use crate::pipeline::fire::rs::{prepare, settle};
    use crate::store::rs::RsGeometry;

    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let tracker = Arc::new(VmTracker::new(64));
    let model = budgeted_model(&tracker, Some(27));
    let port = Arc::new(RegistryPool::new(model, 0, true).with_vm_swap_pages(4096));
    tracker.on_capacity(stated(40));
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
    let planner = Arc::new(ResidencyPlanner::new(port.clone() as Arc<dyn PoolPort>));
    let (pid, _residency) = kv_holder(&planner, model, u64::from(10 * LIST));
    let (rs_free, _) = port.rs_stats();
    assert_eq!(rs_free.slots, 0, "the checkpoint's record holds the room");

    // A checkpoint the ask's quote counted, dropped for it, has it quote
    // again ([`Acquired::Requote`]): the caller asks once more.
    let mut served = None;
    for _ in 0..2 {
        let mut ask: Ask<'_> = Box::pin(planner.acquire(pid, pid, one_record()));
        served = beat(&planner, &mut ask, PASSES).await;
        if !matches!(served, Some(Ok(Acquired::Requote))) {
            break;
        }
    }
    let served = served.unwrap_or_else(|| {
        panic!(
            "served within {PASSES} passes; plan: {}",
            head_end(&planner)
        )
    });
    assert!(
        matches!(served, Ok(Acquired::Granted(_))),
        "{}",
        said(&served)
    );
}

/// The budget shrinks under a fire in flight, past what is held: the head
/// asking waits on that fire (something in flight: no stall, no failure),
/// and the budget's recovery serves it.
#[tokio::test(flavor = "current_thread")]
async fn a_budget_shrunk_under_a_fire_in_flight_waits_on_it_and_recovers() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let tracker = Arc::new(VmTracker::new(64));
    let model = budgeted_model(&tracker, None);
    let port = Arc::new(RegistryPool::new(model, 0, true).with_vm_swap_pages(4096));
    tracker.on_capacity(stated(8));
    let planner = Arc::new(ResidencyPlanner::new(port.clone() as Arc<dyn PoolPort>));
    let (firing, _firing_residency) = kv_holder(&planner, model, u64::from(4 * LIST));
    let fire = planner.fire_in_flight(firing);
    let (head, _head_residency) = process(&planner);

    tracker.on_capacity(stated(3));
    assert_eq!(port.free_chunks(), 0, "the budget is under what is held");
    let mut ask = ask(&planner, head, pages(LIST));
    assert!(
        beat(&planner, &mut ask, PASSES).await.is_none(),
        "it waits on the fire in flight, never failed for it; plan: {}",
        head_end(&planner)
    );

    tracker.on_capacity(stated(8));
    let served = match ask.as_mut().now_or_never() {
        Some(served) => served,
        None => beat(&planner, &mut ask, PASSES)
            .await
            .unwrap_or_else(|| panic!("served on the recovered budget: {}", head_end(&planner))),
    };
    assert!(
        matches!(served, Ok(Acquired::Granted(_))),
        "{}",
        said(&served)
    );
    drop(served);
    drop(fire);
    planner.unregister(head);
    tracker.on_capacity(stated(1));
    let mut mixed = one_record();
    mixed.kv_pages = LIST;
    let mut premature = Vec::new();
    for demand in [pages(2 * LIST), mixed, pages(LIST)] {
        let mut waiting: Ask<'_> = Box::pin(planner.acquire(firing, firing, demand));
        if let Some(result) = beat(&planner, &mut waiting, PASSES).await {
            premature.push((demand, result.err().map(|e| e.lead(e.to_string()))));
            continue;
        }
        tracker.on_capacity(stated(8));
        assert_eq!(said(&waiting.now_or_never().unwrap()), "granted");
        tracker.on_capacity(stated(1));
    }
    assert!(premature.is_empty(), "{premature:#?}");
}

/// The stopped request: its process ends (the client's stop terminates it:
/// its task is aborted, its ask dropped, and it leaves the planner). Its
/// queued ask goes with it, and the one behind it heads the queue.
#[tokio::test(flavor = "current_thread")]
async fn a_stopped_requests_queued_ask_is_withdrawn() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let tracker = Arc::new(VmTracker::new(64));
    let model = budgeted_model(&tracker, None);
    let (_port, planner, _firing, fire) = firing_under_the_budget(&tracker, model);
    let (stopped, _stopped_residency) = process(&planner);
    let (next, _next_residency) = process(&planner);
    let stopped_ask = ask(&planner, stopped, one_record());
    let mut next_ask = ask(&planner, next, one_record());
    assert_eq!(
        planner.with_inner(|inner| inner.unmet_head().map(|(_, waiter)| waiter.pid)),
        Some(stopped),
        "the older ask heads the queue"
    );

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
    tracker.on_capacity(stated(7));
    let acquired = next_ask
        .as_mut()
        .now_or_never()
        .expect("the next ask is served on the risen budget")
        .expect("granted");
    assert!(matches!(acquired, Acquired::Granted(_)));
    drop(acquired);
    drop(fire);
}

/// The process leaves while its ask still waits (no abort reached it yet):
/// its ask ends, cancelled, rather than waiting on.
#[tokio::test(flavor = "current_thread")]
async fn a_departed_processs_waiting_ask_ends_cancelled() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let tracker = Arc::new(VmTracker::new(64));
    let model = budgeted_model(&tracker, None);
    let (_port, planner, _firing, fire) = firing_under_the_budget(&tracker, model);
    let (pid, _residency) = process(&planner);
    let mut ask = ask(&planner, pid, one_record());
    planner.unregister(pid);
    let ended = ask
        .as_mut()
        .now_or_never()
        .expect("its ask ends as it leaves");
    assert!(
        matches!(ended, Err(PlannerError::Cancelled)),
        "{}",
        said(&ended)
    );
    assert!(planner.with_inner(|inner| inner.queue.is_empty()));
    drop(fire);
}

/// The field's first stall: a decode step short of one kv page under the
/// budget, an idle checkpoint's record holding two of the budget's chunks.
/// The checkpoint is idle state: it goes for the page.
#[tokio::test(flavor = "current_thread")]
async fn a_page_short_under_the_budget_takes_an_idle_checkpoints_chunks() {
    use crate::pipeline::fire::rs::{prepare, settle};
    use crate::store::rs::RsGeometry;

    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let tracker = Arc::new(VmTracker::new(64));
    let model = budgeted_model(&tracker, None);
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
    let mut ask: Ask<'_> = Box::pin(planner.acquire(pid, pid, pages(1)));
    let acquired = ask
        .as_mut()
        .now_or_never()
        .expect("the checkpoint's chunks give the page")
        .expect("granted");
    assert!(matches!(acquired, Acquired::Granted(_)));
    drop(acquired);
    port.release_device(held);
}

/// The budget stays where it is. The head asks a record (two chunks); the
/// budget leaves one, and a queued holder's kv fills the rest. Room is made
/// under the budget: the holder's chunks are emptied (its kv moved off the
/// device, the shard's own move), and the head is served with no rise.
#[tokio::test(flavor = "current_thread")]
async fn a_head_short_under_a_fixed_budget_is_served_by_emptying_chunks_it_covers() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let tracker = Arc::new(VmTracker::new(64));
    let model = budgeted_model(&tracker, None);
    let port = Arc::new(RegistryPool::new(model, 0, true).with_vm_swap_pages(4096));
    tracker.on_capacity(stated(5));
    let planner = Arc::new(ResidencyPlanner::new(port.clone() as Arc<dyn PoolPort>));
    let (head, _head_residency) = process(&planner);
    let (holder, _holder_residency) = kv_holder(&planner, model, u64::from(4 * LIST));
    assert_eq!(port.free_chunks(), 1, "one chunk left");

    let mut ask: Ask<'_> = Box::pin(planner.acquire(head, head, one_record()));
    // The holder waits in the queue behind the head: no fire of its is on
    // its way, and its chunks are the budget's room.
    let mut holder_ask: Ask<'_> = Box::pin(planner.acquire(holder, holder, pages(1)));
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
        Some(5 * LIST),
        "the budget never moved"
    );
}

/// A small, seeded generator: the run is the same on every machine.
struct Rng(u64);

impl Rng {
    fn next(&mut self, below: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % below.max(1)
    }
}

/// The progress invariant under random budget moves, asks, frees, fires
/// and cancellations on a small pool: after every step and the planner's
/// bounded passes, never a queue with an ask waiting, nothing in flight,
/// and no end (served, or failed by name).
#[tokio::test(flavor = "current_thread")]
async fn no_ask_waits_with_nothing_in_flight_under_random_budget_moves() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let mut ends = Ends::default();
    for seed in 1..=96u64 {
        run_invariant(seed, &mut ends).await;
    }
    // The run reaches every end, and waits with something in flight: a
    // run that served every ask at once would prove nothing.
    eprintln!("{ends:?}");
    assert!(
        ends.granted > 0 && ends.failed > 0 && ends.waited_in_flight > 0,
        "{ends:?}"
    );
}

/// How the random run's asks ended, and how often one waited on something
/// in flight past a step's passes.
#[derive(Debug, Default)]
struct Ends {
    granted: u32,
    failed: u32,
    other: u32,
    waited_in_flight: u32,
}

struct Lane<'a> {
    pid: ProcessId,
    _residency: Arc<Mutex<ProcessResidency>>,
    ask: Option<(Ask<'a>, Demand)>,
    grants: Vec<Acquired>,
    fire: Option<super::in_flight::FireInFlight>,
    idle: bool,
}

/// A lane neither asking nor firing is idle (a session between turns):
/// the planner's runnable lanes are the step to come, and here only the
/// test fires them. Told as it changes, as the runtime tells it.
fn mark_idle(planner: &Arc<ResidencyPlanner>, lanes: &mut [Lane<'_>]) {
    for lane in lanes {
        let idle = lane.ask.is_none() && lane.fire.is_none();
        if idle != lane.idle {
            planner.set_idle(lane.pid, idle);
            lane.idle = idle;
        }
    }
}

async fn run_invariant(seed: u64, ends: &mut Ends) {
    let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let tracker = Arc::new(VmTracker::new(64));
    let model = budgeted_model(&tracker, None);
    let port = Arc::new(RegistryPool::new(model, 0, true).with_vm_swap_pages(4096));
    tracker.on_capacity(stated(12));
    let planner = Arc::new(ResidencyPlanner::new(port.clone() as Arc<dyn PoolPort>));
    planner.arm_drain_task();
    test_clock::start();
    let mut lanes: Vec<Lane<'_>> = Vec::new();
    for at in 0..4 {
        let (pid, residency) = if at % 2 == 0 {
            kv_holder(&planner, model, 1 + rng.next(u64::from(2 * LIST)))
        } else {
            process(&planner)
        };
        lanes.push(Lane {
            pid,
            _residency: residency,
            ask: None,
            grants: Vec::new(),
            fire: None,
            idle: false,
        });
    }
    let mut log: Vec<String> = Vec::new();
    for step in 0..48 {
        let at = rng.next(lanes.len() as u64) as usize;
        match rng.next(7) {
            0 | 1 => {
                let budget = 3 + rng.next(12) as u32;
                log.push(format!("{step}: budget {budget}"));
                tracker.on_capacity(stated(budget));
            }
            2 | 3 if lanes[at].ask.is_none() => {
                let demand = if rng.next(3) == 0 {
                    one_record()
                } else {
                    pages(1 + rng.next(u64::from(3 * LIST)) as u32)
                };
                log.push(format!("{step}: lane {at} asks {demand:?}"));
                let pid = lanes[at].pid;
                if lanes[at].idle {
                    planner.set_idle(pid, false);
                    lanes[at].idle = false;
                }
                let ask: Ask<'_> = Box::pin(planner.acquire(pid, pid, demand));
                lanes[at].ask = Some((ask, demand));
            }
            4 => {
                log.push(format!("{step}: lane {at} cancels and frees"));
                lanes[at].ask = None;
                lanes[at].grants.clear();
                lanes[at].fire = None;
            }
            5 => {
                let firing = lanes[at].fire.is_some();
                log.push(format!(
                    "{step}: lane {at} fire {}",
                    if firing { "lands" } else { "goes" }
                ));
                if firing {
                    lanes[at].grants.clear();
                }
                lanes[at].fire = if firing {
                    None
                } else {
                    if lanes[at].idle {
                        planner.set_idle(lanes[at].pid, false);
                        lanes[at].idle = false;
                    }
                    Some(planner.fire_in_flight(lanes[at].pid))
                };
            }
            _ => {
                // A fire lands for good, and its lane's grants go back.
                log.push(format!("{step}: lane {at} settles"));
                lanes[at].fire = None;
                lanes[at].grants.clear();
            }
        }
        mark_idle(&planner, &mut lanes);
        for pass in 0..PASSES * 2 {
            settle_asks(&planner, &mut lanes, &mut log, step, ends);
            mark_idle(&planner, &mut lanes);
            if pass == PASSES
                && planner.with_inner(|inner| inner.unmet_head().is_some() && inner.truly_wedged())
            {
                test_clock::advance(super::plan::STALL_LIMIT);
            }
            tokio::task::yield_now().await;
            planner.tick();
        }
        settle_asks(&planner, &mut lanes, &mut log, step, ends);
        let waiting: Vec<usize> = (0..lanes.len())
            .filter(|&at| lanes[at].ask.is_some())
            .collect();
        let fires = lanes.iter().any(|lane| lane.fire.is_some());
        let quiet = planner.with_inner(|inner| inner.nothing_in_flight());
        if !waiting.is_empty() && (fires || !quiet) {
            ends.waited_in_flight += 1;
        }
        if !waiting.is_empty() && !fires && quiet {
            panic!(
                "seed {seed} step {step}: lanes {waiting:?} wait with nothing in flight and no \
                 end; plan: {}; runnable {}; free chunks {}; budget {:?} pages; fleet: {}; log:\n{}",
                head_end(&planner),
                planner.with_inner(|inner| inner.runnable()),
                port.free_chunks(),
                tracker.target_capacity_pages(),
                lanes
                    .iter()
                    .enumerate()
                    .map(|(at, lane)| planner.with_inner(|inner| {
                        let proc = inner.procs.get(&lane.pid);
                        format!(
                            "[{at} held={} rs={} state={:?} idle={:?} killing={} blocked={}/{}]",
                            super::holdings::held_page_count(lane.pid, model, 0),
                            super::holdings::held_rs_units(lane.pid, model, 0),
                            proc.map(|proc| proc.state),
                            proc.map(|proc| proc.idle),
                            inner.killing.contains(&lane.pid),
                            inner.host_swap_blocked.contains(&lane.pid),
                            inner.prepare_blocked.contains(&lane.pid),
                        )
                    }))
                    .collect::<Vec<_>>()
                    .join(" "),
                log.join("\n")
            );
        }
    }
    test_clock::stop();
    for lane in &mut lanes {
        lane.ask = None;
        lane.grants.clear();
        lane.fire = None;
    }
}

/// Each ask that ended: a grant is taken by the lane's fire at once (in
/// flight until the test lands it, its grant given back then), as a
/// runtime's lane fires on what it was granted.
fn settle_asks(
    planner: &Arc<ResidencyPlanner>,
    lanes: &mut [Lane<'_>],
    log: &mut Vec<String>,
    step: usize,
    ends: &mut Ends,
) {
    for (at, lane) in lanes.iter_mut().enumerate() {
        let Some((ask, _)) = lane.ask.as_mut() else {
            continue;
        };
        let Some(done) = ask.as_mut().now_or_never() else {
            continue;
        };
        log.push(format!("{step}: lane {at} ask ends: {}", said(&done)));
        match &done {
            Ok(Acquired::Granted(_)) => ends.granted += 1,
            Err(PlannerError::Starved { .. }) => ends.failed += 1,
            _ => ends.other += 1,
        }
        lane.ask = None;
        if let Ok(acquired @ Acquired::Granted(_)) = done {
            lane.grants.push(acquired);
            if lane.fire.is_none() {
                lane.fire = Some(planner.fire_in_flight(lane.pid));
            }
        }
    }
}

/// The field's lone-lane hang (a lane of an agentic loop, the budget moving
/// under pressure), held still: a lane and a neighbour each hold two
/// chunks of kv, the budget stating just what they hold. The budget
/// shrinks by a chunk under them, and the lane asks a record (two chunks).
/// Even with the neighbour's kv moved off, one chunk is left: no step
/// serves the lane, and nothing is in flight to land. It fails by name
/// after the stall limit. Before, the neighbour's kv read as room the
/// policy might still free, and the lane waited for good with nothing in
/// flight ("no pick: the policy is asked"). The random run below found it
/// (seed 14); without a neighbour, a lane already ended.
#[tokio::test(flavor = "current_thread")]
async fn a_lane_beside_a_neighbour_on_the_device_ends_when_the_budget_shrinks_under_it() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let tracker = Arc::new(VmTracker::new(64));
    let model = budgeted_model(&tracker, None);
    let port = Arc::new(RegistryPool::new(model, 0, true).with_vm_swap_pages(4096));
    let held: u32 = 2;
    tracker.on_capacity(stated(2 * held));
    let planner = Arc::new(ResidencyPlanner::new(port.clone() as Arc<dyn PoolPort>));
    let (lane, _lane_residency) = kv_holder(&planner, model, u64::from(held * LIST));
    let (_neighbour, _neighbour_residency) = kv_holder(&planner, model, u64::from(held * LIST));
    assert_eq!(port.free_chunks(), 0, "the budget holds what they hold");

    tracker.on_capacity(stated(2 * held - 1));
    planner.arm_drain_task();
    let wake_limit = crate::policy::pressure::AGAIN * 3;
    test_clock::start();
    let mut waiting = ask(&planner, lane, one_record());
    assert!(
        tokio::time::timeout(wake_limit, waiting.as_mut())
            .await
            .is_err()
    );
    test_clock::advance(std::time::Duration::from_secs(19));
    assert!(
        tokio::time::timeout(wake_limit, waiting.as_mut())
            .await
            .is_err()
    );
    test_clock::advance(std::time::Duration::from_secs(1));
    let ended = tokio::time::timeout(wake_limit, waiting.as_mut()).await;
    test_clock::stop();
    let ended = ended.expect("the drain task applies the stall limit without another event");
    match ended {
        Err(PlannerError::Starved {
            cause: StarveCause::CannotFreeRoom,
            ..
        }) => {}
        other => panic!("expected the stall limit error, got {}", said(&other)),
    }
    assert!(planner.with_inner(|inner| inner.unmet_head().is_none()));
}

/// The shard's active-pin debt (the budget fallen under what is pinned)
/// preempts a victim with a fire on its way: a fire holding its kv set
/// (a lease), sealed into a frame beside other lanes' fires. Its sets are
/// moved off the device only once that fire lands, as every eviction's
/// are (fenced, then quiesced): moved at once, the fire reached the shard
/// referring to a record no longer pinned, and the shard refused the whole
/// launch, failing every lane in its frame ("Fire referenced unpinned or
/// unallocated record", an agentic loop under a moving budget).
#[tokio::test(flavor = "current_thread")]
async fn a_victim_of_pin_debt_is_moved_off_only_once_its_fire_lands() {
    use crate::store::kv::working_set::KvWorkingSet;

    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let tracker = Arc::new(VmTracker::new(64));
    let model = budgeted_model(&tracker, None);
    let port = Arc::new(RegistryPool::new(model, 0, true).with_vm_swap_pages(4096));
    tracker.on_capacity(stated(12));
    let planner = Arc::new(ResidencyPlanner::new(port.clone() as Arc<dyn PoolPort>));
    let held = u64::from(2 * LIST);
    let ws = kv_set(model, held);
    let set = KvWorkingSet::new(model, 0, ws, PAGE_TOKENS);
    let victim = ProcessId::new_v4();
    let residency = Arc::new(Mutex::new(ProcessResidency::default()));
    residency
        .lock()
        .unwrap()
        .kv_working_sets
        .insert((model, 0, ws), set.suspend_handle());
    register_residency(victim, Arc::downgrade(&residency));
    admitted(&planner, victim);
    let suspended = || {
        let stores = get(model, 0);
        crate::store::registry::with_kv_lock(&stores.kv, "test-suspended", |kv| {
            kv.vm_suspended_total()
        })
    };

    let fire = planner.fire_in_flight(victim);
    let lease = set.fire_lease().expect("the set takes a fire");
    let picked = planner.preempt_for_pin_debt(held as u32);
    assert_eq!(picked, vec![victim], "the one resident covers the debt");
    for _ in 0..PASSES {
        tokio::task::yield_now().await;
    }
    assert_eq!(
        suspended(),
        0,
        "nothing of the victim's is moved off while its fire is on its way"
    );

    drop(lease);
    drop(fire);
    for _ in 0..PASSES {
        if suspended() != 0 {
            break;
        }
        tokio::task::yield_now().await;
    }
    assert_eq!(
        suspended() as u64,
        held,
        "its fire landed: its pages are moved off"
    );
    drop(set);
}

/// The shard tells its active-pin debt from its own thread, outside the
/// runtime: the handler the boot installs ([`ResidencyPlanner::pin_debt_handler`])
/// starts the victim's eviction on the runtime all the same, and its pages
/// are moved off. Called there bare, no eviction could start: each failed
/// as it began, the victim stood resident, and every tick picked it again
/// (hundreds of picks a run, the debt never paid).
#[tokio::test(flavor = "current_thread")]
async fn pin_debt_told_from_the_shards_thread_evicts_its_victim() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let tracker = Arc::new(VmTracker::new(64));
    let model = budgeted_model(&tracker, None);
    let port = Arc::new(RegistryPool::new(model, 0, true).with_vm_swap_pages(4096));
    tracker.on_capacity(stated(12));
    let planner = Arc::new(ResidencyPlanner::new(port.clone() as Arc<dyn PoolPort>));
    let held = 2 * LIST;
    let (victim, _residency) = kv_holder(&planner, model, u64::from(held));
    tracker.set_debt_handler(planner.pin_debt_handler());
    let suspended = || {
        let stores = get(model, 0);
        crate::store::registry::with_kv_lock(&stores.kv, "test-suspended", |kv| {
            kv.vm_suspended_total()
        })
    };

    let shard = Arc::clone(&tracker);
    std::thread::spawn(move || {
        let mut update = stated(12);
        update.pinned_pages = update.target_capacity_pages + held;
        shard.on_capacity(update);
    })
    .join()
    .unwrap();
    for _ in 0..PASSES {
        if suspended() != 0 {
            break;
        }
        tokio::task::yield_now().await;
    }
    assert_eq!(
        suspended(),
        held as usize,
        "the victim's pages are moved off; planner: {}",
        planner
            .with_inner(|inner| format!("{:?}", inner.procs.get(&victim).map(|proc| proc.state)))
    );
}
