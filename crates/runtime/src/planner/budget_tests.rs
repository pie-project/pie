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

use std::collections::HashSet;
use std::pin::Pin;
use std::sync::{Arc, Mutex};

use futures::FutureExt;

use crate::inferlet::process::residency::{ProcessResidency, register_residency};
use crate::rt::test_clock;
use crate::store::registry::{EngineStores, get, register_model_with_chunks};
use crate::store::rs::RsUnits;
use crate::store::vm::{GuestItem, VmTracker};

use super::error::{PlannerError, StarveCause};
use super::grant::Demand;
use super::pool::{PoolPort, RegistryPool};
use super::{Acquired, ProcessId, ResidencyPlanner};

#[path = "given_back_tests.rs"]
mod given_back_tests;
#[path = "idle_cache_tests.rs"]
mod idle_cache_tests;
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
        guest_chunks: 0,
        guest_open: 0,
        refused_at: None,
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
    budgeted_model_of(crate::store::shared::tests::facts(), tracker, record)
}

fn budgeted_model_of(
    mut facts: ::engine::chunk::ChunkFacts,
    tracker: &Arc<VmTracker>,
    record: Option<u32>,
) -> usize {
    if let Some(pieces) = record {
        let gdn = &mut facts.shapes[1];
        gdn.kind = ::engine::chunk::SlotKind::Fixed { pieces };
        gdn.slot_bytes = facts.chunk_bytes;
        gdn.slots_per_chunk = 1;
        facts.validate().unwrap();
    }
    let pool = crate::store::shared::SharedPool::new(&facts).unwrap();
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
fn kv_set(model: usize, engine: usize, pages: u64) -> crate::store::kv::page_table::WorkingSetId {
    let stores = get(model, engine);
    crate::store::registry::with_kv_lock(&stores.kv, "test-holder", |kv| kv_set_in(kv, pages))
}

fn kv_set_in(
    kv: &mut crate::store::kv::KvStore,
    pages: u64,
) -> crate::store::kv::page_table::WorkingSetId {
    let ws = kv.create_working_set();
    kv_grown(kv, ws, pages);
    ws
}

/// `ws` with `pages` written after what it maps.
fn kv_grown(
    kv: &mut crate::store::kv::KvStore,
    ws: crate::store::kv::page_table::WorkingSetId,
    pages: u64,
) {
    use crate::store::kv::write::PageCommit;
    let indexes: Vec<u64> = kv.reserve(ws, pages).unwrap().collect();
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
}

/// A process holding `pages` kv pages of its own (a working set its
/// residency names), registered and admitted.
fn kv_holder(
    planner: &ResidencyPlanner,
    model: usize,
    pages: u64,
) -> (ProcessId, Arc<Mutex<ProcessResidency>>) {
    kv_holder_on(planner, model, 0, pages)
}

fn kv_holder_on(
    planner: &ResidencyPlanner,
    model: usize,
    engine: usize,
    pages: u64,
) -> (ProcessId, Arc<Mutex<ProcessResidency>>) {
    use crate::store::kv::working_set::KvSuspendHandle;
    let ws = kv_set(model, engine, pages);
    let pid = ProcessId::new_v4();
    let residency = Arc::new(Mutex::new(ProcessResidency::default()));
    residency
        .lock()
        .unwrap()
        .kv_working_sets
        .insert((model, engine, ws), KvSuspendHandle::detached());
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

/// The field's second stall, its shape: one lane, its records 28 chunks,
/// its own kv filling the budget, no other process, the budget fixed. No
/// move serves it (it alone holds the room, and its kv is what it runs
/// on). It is refused as past the device beside what it holds, its client
/// told the memory it lacks; it never waits with nothing in flight. Before, it waited for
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
        Err(PlannerError::PastDevice { .. }) => {}
        other => panic!("refused as past the device, not {}", said(&other)),
    }
    assert!(planner.with_inner(|inner| inner.unmet_head().is_none()));
    assert_eq!(
        tracker.target_capacity_pages(),
        40 * LIST,
        "the budget never moved"
    );
}

/// A lane's pages lie over three chunks, half of each left by lanes gone, and
/// it asks a record (two chunks) of a budget of four. A shard that packs kv
/// lays them in two, and the count grants the record. One that does not has no
/// room for it: nothing is left to go, so the ask ends by name.
#[tokio::test(flavor = "current_thread")]
async fn a_lane_s_scattered_pages_leave_the_room_they_take_packed() {
    use crate::store::kv::working_set::KvSuspendHandle;
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    for packs in [true, false] {
        let tracker = Arc::new(VmTracker::new(64));
        let model = budgeted_model(&tracker, None);
        let port = Arc::new(RegistryPool::new(model, 0, true).with_vm_swap_pages(4096));
        tracker.on_capacity(stated(4));
        let stores = get(model, 0);
        if packs {
            let shared = stores.shared.as_ref().unwrap();
            shared.lock().unwrap().shard_packs_records();
        }
        let planner = Arc::new(ResidencyPlanner::new(port.clone() as Arc<dyn PoolPort>));
        planner.arm_drain_task();
        let sets: Vec<_> = (0..6)
            .map(|_| kv_set(model, 0, u64::from(LIST / 2)))
            .collect();
        let (pid, residency) = process(&planner);
        for (at, &ws) in sets.iter().enumerate() {
            if at % 2 == 0 {
                (residency.lock().unwrap().kv_working_sets)
                    .insert((model, 0, ws), KvSuspendHandle::detached());
                continue;
            }
            crate::store::registry::with_kv_lock(&stores.kv, "test-gone", |kv| {
                let epoch = kv.retired_through();
                kv.release_working_set(ws, epoch);
            });
        }
        assert_eq!(port.free_chunks(), 1, "each chunk is half its own");
        let mut ask: Ask<'_> = Box::pin(planner.acquire(pid, pid, one_record()));
        // (served before the limit, or found at the queue's head and then ended)
        let mut ended = beat(&planner, &mut ask, PASSES).await;
        assert_eq!(ended.is_some(), packs, "{}", head_end(&planner));
        if ended.is_none() {
            ended = beat_after_stall(&planner, &mut ask).await;
        }
        let ended = ended.unwrap_or_else(|| panic!("no end; {}", head_end(&planner)));
        match (packs, &ended) {
            (true, Ok(Acquired::Granted(_))) => {}
            // (none to wait for: it is told so)
            (false, Err(error @ PlannerError::Starved { .. })) => {
                assert_eq!(error.code(), Some("starved"));
                assert!(!error.to_string().contains("other chats"), "{error}");
            }
            _ => panic!("packs: {packs}; ended {}", said(&ended)),
        }
        drop(ended);
        let held = crate::store::registry::with_kv_lock(&stores.kv, "test-held", |kv| {
            let sets = sets.iter().step_by(2);
            sets.map(|&ws| kv.page_len(ws).unwrap()).sum::<u64>()
        });
        assert_eq!(held, u64::from(3 * LIST / 2), "its pages stay its own");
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

/// The room a lane lacks is idle cache a reader outside the fleet holds (a
/// snapshot being saved, a helper's export): no reclaim takes it, no fire is in
/// flight, and nobody fails for want of it while the reader reads. The reader's
/// end frees no slot, it only leaves the cache idle: told of it alone, with no
/// pass asked for, the planner takes the cache and serves the lane.
#[tokio::test(flavor = "current_thread")]
async fn a_lane_waiting_on_cache_a_reader_holds_is_served_as_the_reader_ends() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let tracker = Arc::new(VmTracker::new(64));
    let model = budgeted_model(&tracker, None);
    tracker.on_capacity(stated(2));
    let port = Arc::new(RegistryPool::new(model, 0, true).with_vm_swap_pages(4096));
    let planner = Arc::new(ResidencyPlanner::new(port as Arc<dyn PoolPort>));
    let stores = get(model, 0);
    let reader = crate::store::registry::with_kv_lock(&stores.kv, "test-reader", |kv| {
        let ws = kv.create_shared_working_set();
        kv_grown(kv, ws, u64::from(LIST));
        let tokens: Vec<u32> = (0..LIST * PAGE_TOKENS).collect();
        let slots = (kv.slot_hashes(ws, 0, &tokens, PAGE_TOKENS)).unwrap();
        let slots = slots.unwrap();
        let keys = kv.page_keys(ws, 0, &slots, PAGE_TOKENS).unwrap().unwrap();
        kv.seal_rows(ws, 0, &slots, PAGE_TOKENS, &[]).unwrap();
        kv.keep_checkpoint(ws, u64::from(LIST), None);
        kv.release_working_set(ws, kv.current_epoch());
        kv.retire_idle();
        let run = kv.cached_run(&keys);
        kv.pin_resident(&run).expect("cached on the device").0
    });
    let (pid, _residency) = kv_holder(&planner, model, u64::from(LIST));

    let mut waits = ask(&planner, pid, pages(1));
    let early = beat(&planner, &mut waits, PASSES).await;
    assert!(early.is_none(), "{:?}", early.as_ref().map(said));

    crate::store::registry::with_kv_lock(&stores.kv, "test-reader", |kv| {
        kv.release_reader(reader);
    });
    let mut served = None;
    for _ in 0..PASSES {
        if served.is_none() {
            served = waits.as_mut().now_or_never();
        }
        tokio::task::yield_now().await;
    }
    assert!(
        matches!(served, Some(Ok(Acquired::Granted(_) | Acquired::Requote))),
        "{:?}; plan: {}",
        served.as_ref().map(said),
        head_end(&planner)
    );
}

/// A guest's state takes a chunk while the chats hold every one: the free
/// slots of the chunks open here are past what the card has, and none is
/// handed out, or the step written there was refused. As pages go, those the
/// card does have are. One that wants more waits for its neighbour's step, and
/// is served as the guest's chunk comes back, with no pass asked for; alone,
/// and past what the card has, it is refused by name at once.
#[tokio::test(flavor = "current_thread")]
async fn no_page_past_what_the_card_has_is_handed_out() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    for alone in [false, true] {
        let tracker = Arc::new(VmTracker::new(64));
        let model = budgeted_model(&tracker, None);
        tracker.on_capacity(stated(4));
        let port = Arc::new(RegistryPool::new(model, 0, true).with_vm_swap_pages(4096));
        let planner = Arc::new(ResidencyPlanner::new(port as Arc<dyn PoolPort>));
        let stores = get(model, 0);
        let free = || {
            crate::store::registry::with_kv_lock(&stores.kv, "test-free", |kv| {
                kv.available_pages() as u32
            })
        };
        let few = kv_set(model, 0, 3);
        let beside = if alone { 0 } else { 2 };
        let (pid, _residency) = kv_holder(&planner, model, u64::from(3 * LIST - 1 - beside));
        let other = (!alone).then(|| kv_holder(&planner, model, u64::from(beside)));
        assert_eq!(free(), LIST - 2, "in the fourth chunk");
        tracker.on_capacity(stated(3));
        assert_eq!(free(), 0, "two are out past the three chunks");
        crate::store::registry::with_kv_lock(&stores.kv, "test-gone", |kv| {
            kv.release_working_set(few, kv.retired_through());
        });
        assert_eq!(free(), 1, "of the three chunks, whichever hold the rest");

        let Some((other, _residency)) = other else {
            let refused = planner.acquire(pid, pid, pages(2)).now_or_never();
            assert!(
                matches!(refused, Some(Err(PlannerError::Hog { .. }))),
                "{:?}",
                refused.as_ref().map(said)
            );
            continue;
        };
        let _step = planner.fire_in_flight(other);
        let mut waits = ask(&planner, pid, pages(2));
        let early = beat(&planner, &mut waits, PASSES).await;
        assert!(early.is_none(), "{:?}", early.as_ref().map(said));
        tracker.on_capacity(stated(4));
        let mut served = None;
        for _ in 0..PASSES {
            if served.is_none() {
                served = waits.as_mut().now_or_never();
            }
            tokio::task::yield_now().await;
        }
        assert!(
            matches!(served, Some(Ok(Acquired::Granted(_)))),
            "{:?}; plan: {}",
            served.as_ref().map(said),
            head_end(&planner)
        );
    }
}

/// A chat of a model with recurrent state: `pages` of kv, after `gone` others
/// let go again, and `records` of state in working sets of its own.
fn hybrid_holder(
    planner: &ResidencyPlanner,
    model: usize,
    (pages, gone, records): (u32, u32, u32),
) -> (ProcessId, Arc<Mutex<ProcessResidency>>) {
    let stores = get(model, 0);
    let few = kv_set(model, 0, u64::from(gone));
    let (pid, residency) = kv_holder(planner, model, u64::from(pages));
    crate::store::registry::with_kv_lock(&stores.kv, "test-gone", |kv| {
        kv.release_working_set(few, kv.retired_through());
    });
    let geometry = crate::store::rs::RsGeometry {
        state_size: 4096,
        buffer_page_tokens: PAGE_TOKENS,
    };
    let mut rs = stores.rs.lock().unwrap();
    for _ in 0..records {
        let ws = rs.create_working_set(geometry);
        let write = (rs.prepare_group(ws, true, false, None, None, None)).unwrap();
        let written = rs.publish_prepared(write).unwrap();
        rs.settle(written);
        (residency.lock().unwrap().rs_working_sets).insert((model, 0, ws));
    }
    drop(rs);
    (pid, residency)
}

/// The same where a step wants a page and a record: with more chunks held than
/// the card covers, the free pieces in the record's chunks are none either.
/// What says whether both fit, what counts each and what takes them agree.
#[tokio::test(flavor = "current_thread")]
async fn a_page_and_a_record_past_what_the_card_has_are_not_handed_out() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let tracker = Arc::new(VmTracker::new(64));
    let model = budgeted_model(&tracker, None);
    tracker.on_capacity(stated(6));
    let port = Arc::new(RegistryPool::new(model, 0, true).with_vm_swap_pages(4096));
    let planner = Arc::new(ResidencyPlanner::new(port.clone() as Arc<dyn PoolPort>));
    // Two chunks of kv, three of the records' large pieces, one of the small.
    let (pid, _residency) = hybrid_holder(&planner, model, (LIST + 2, 0, 3));
    let stores = get(model, 0);
    let record = one_record().rs;
    let room = || {
        let shared = stores.shared.as_ref().unwrap().lock().unwrap();
        let mut needs = shared.state_takes(record);
        needs.push((shared.list().unwrap().pool, 1));
        let fits = shared.pool().fits(&needs);
        (fits, shared.records_available())
    };
    assert_eq!(room(), (true, 1), "all in chunks open already");
    assert_eq!(port.rs_short_chunks(record), 0);
    tracker.on_capacity(stated(5));
    assert_eq!(room(), (false, 0));
    assert!(port.rs_short_chunks(record) > 0);
    assert!(stores.rs.lock().unwrap().reserve(record).is_none());

    let both = Demand {
        kv_pages: 1,
        rs: record,
    };
    let mut waits: Ask<'_> = Box::pin(planner.acquire(pid, pid, both));
    let ended = beat_after_stall(&planner, &mut waits).await;
    assert!(
        matches!(ended, Some(Err(_))),
        "{:?}; plan: {}",
        ended.as_ref().map(said),
        head_end(&planner)
    );
}

/// A lone chat of a model with recurrent state holds nearly the whole card, a
/// guest's state takes a chunk of it, and the chat wants all that is left, or
/// more: it is served or refused by name, and never left waiting.
#[tokio::test(flavor = "current_thread")]
async fn a_lone_hybrid_chat_over_its_card_is_served_or_refused() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let (mut served, mut refused) = (0, 0);
    // Three records in four chunks, with pieces for one more, and kv in twenty.
    for (gone, packs) in [(0, false), (0, true), (12, false), (12, true)] {
        for (kv_pages, records) in [(1, 0), (4, 0), (5, 0), (0, 1), (4, 1), (20, 1)] {
            let tracker = Arc::new(VmTracker::new(64));
            let model = budgeted_model(&tracker, None);
            tracker.on_capacity(stated(24));
            if packs {
                let shared = get(model, 0).shared.clone().unwrap();
                shared.lock().unwrap().shard_packs_records();
            }
            let port = Arc::new(RegistryPool::new(model, 0, true).with_vm_swap_pages(4096));
            let planner = Arc::new(ResidencyPlanner::new(port as Arc<dyn PoolPort>));
            planner.arm_drain_task();
            let holds = (19 * LIST + 8 - gone, gone, 3);
            let (pid, _residency) = hybrid_holder(&planner, model, holds);
            tracker.on_capacity(stated(23));
            let wants = Demand {
                kv_pages,
                rs: RsUnits {
                    slots: records,
                    ..RsUnits::default()
                },
            };
            let mut ask: Ask<'_> = Box::pin(planner.acquire(pid, pid, wants));
            // (served before the limit, or found at the queue's head and then ended)
            let mut ended = beat(&planner, &mut ask, PASSES).await;
            if ended.is_none() {
                ended = beat_after_stall(&planner, &mut ask).await;
            }
            let at = format!("{gone} gone, packs {packs}, wants {kv_pages} and {records}");
            match &ended {
                Some(Ok(Acquired::Granted(_))) => {
                    // (packed, its kv leaves the records' free pieces covered)
                    let covered = records == 0 || packs && records == 1;
                    assert!(gone == 12 && kv_pages <= 4 && covered, "{at}");
                    served += 1;
                }
                Some(Err(_)) => refused += 1,
                _ => panic!(
                    "{at}: {:?}; {}",
                    ended.as_ref().map(said),
                    head_end(&planner)
                ),
            }
        }
    }
    assert_eq!((served, refused), (6, 18));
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
    // (801: a lane's own scattered pages; 2063: it asks past the budget left)
    for seed in (1..=96u64).chain([801, 2063]) {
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
    // A stalled head's forced pass is the drain task's, as on a server.
    planner.arm_drain_task();
    // Every other pool has a shard that packs what it places.
    if seed % 2 == 1 {
        let stores = get(model, 0);
        let mut shared = stores.shared.as_ref().unwrap().lock().unwrap();
        shared.shard_packs_records();
    }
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
            if pass == PASSES {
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
                 end; plan: {}; runnable {}; free chunks {}; budget {} pages; fleet: {}; log:\n{}",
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
    let mut ask: Ask<'_> = Box::pin(planner.acquire(lane, lane, one_record()));
    let ended = beat_after_stall(&planner, &mut ask)
        .await
        .unwrap_or_else(|| panic!("ended past the stall limit; plan: {}", head_end(&planner)));
    match ended {
        Err(PlannerError::Starved {
            cause: StarveCause::CannotFreeRoom,
            ..
        }) => {}
        other => panic!(
            "failed by name as the device's sole holder, not {}",
            said(&other)
        ),
    }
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
    let ws = kv_set(model, 0, held);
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

/// A budget stated in whole chunks of the kv list is every page of it to
/// take: all at once, given back, and all at once again (a second request
/// as the first), for a list of real slots and for the list of no bytes a
/// load windowed in every kv row lays beside its rings (its slots a chunk
/// the pages every lane names). Before, a CPU engine stated fewer pages
/// than a chunk holds, the pool counted that as no chunk, and the ask after
/// the first fire's capacity landed fit nowhere.
#[test]
fn every_page_of_a_budget_in_whole_chunks_is_taken_given_back_and_taken_again() {
    for (slot_bytes, per_chunk) in [(1 << 20, LIST), (0, 4096)] {
        for chunks in [1, 2, 7] {
            let tracker = Arc::new(VmTracker::new(64));
            let mut facts = crate::store::shared::tests::facts();
            facts.shapes[0].slot_bytes = slot_bytes;
            facts.shapes[0].slots_per_chunk = per_chunk;
            facts.validate().unwrap();
            let shared = Arc::new(Mutex::new(
                crate::store::shared::SharedPool::new(&facts).unwrap(),
            ));
            let engines = [EngineStores {
                shared: Some(shared),
                ..EngineStores::default()
            }];
            let model = register_model_with_chunks(PAGE_TOKENS, &engines);
            let stores = get(model, 0);
            let pages = (chunks * per_chunk) as usize;
            crate::store::registry::with_kv_lock(&stores.kv, "test-every-page", |kv| {
                kv.attach_vm_tracker(Arc::clone(&tracker));
                tracker.on_capacity(::engine::CapacityUpdate {
                    target_capacity_pages: chunks * per_chunk,
                    guest_chunks: 0,
                    guest_open: 0,
                    refused_at: None,
                    pinned_pages: 0,
                    max_fire_tokens: 0,
                    pressure: 0.0,
                    host_room: None,
                });
                for round in 0..2 {
                    let taken = kv.reserve_device_pages(pages).unwrap_or_else(|| {
                        panic!("{pages} pages of {chunks} chunks of {per_chunk}, round {round}")
                    });
                    assert_eq!(taken.len(), pages);
                    assert!(
                        kv.reserve_device_pages(1).is_none(),
                        "no page past the budget"
                    );
                    kv.release_device_reservation(taken);
                }
            });
        }
    }
}

/// The shard's statement of a budget net of guest state: `chunks` chunks'
/// worth of kv pages, the `guest` chunks the guest holds already out of it.
fn stated_net(chunks: u32, guest: u32) -> ::engine::CapacityUpdate {
    ::engine::CapacityUpdate {
        guest_chunks: guest,
        guest_open: guest,
        refused_at: None,
        ..stated(chunks)
    }
}

/// Two pictures at once in a pool that holds one: each process holds guest
/// state the shard placed, and waits at a bind for more than the two leave
/// free. The chunks are read as theirs, no tier takes them, and the later of
/// the two fails by name at once; closed, its room serves the other.
#[tokio::test(flavor = "current_thread")]
async fn a_bind_short_of_room_two_shard_placed_guests_hold_fails_the_later_one() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    const ENGINE: usize = 9;
    const EACH: u32 = 12;
    let tracker = Arc::new(VmTracker::new(64));
    let facts = crate::store::shared::tests::facts();
    let shared = Arc::new(Mutex::new(
        crate::store::shared::SharedPool::new(&facts).unwrap(),
    ));
    let state = shared.lock().unwrap().pool().free_chunks();
    let mut engines = vec![EngineStores::default(); ENGINE];
    engines.push(EngineStores {
        shared: Some(shared),
        ..EngineStores::default()
    });
    let model = register_model_with_chunks(PAGE_TOKENS, &engines);
    let stores = get(model, ENGINE);
    crate::store::registry::with_kv_lock(&stores.kv, "test-attach-vm", |kv| {
        kv.attach_vm_tracker(Arc::clone(&tracker));
    });
    crate::store::vm::register_tracker(ENGINE, Arc::clone(&tracker));
    let port = Arc::new(RegistryPool::new(model, ENGINE, true).with_vm_swap_pages(4096));
    let planner = Arc::new(ResidencyPlanner::new(port as Arc<dyn PoolPort>));
    let (first, _a) = process(&planner);
    let (later, _b) = process(&planner);
    let left = state - 2 * EACH;
    // The shard states its guest as each is bound.
    tracker.on_capacity(stated_net(state, 0));
    for (id, pid, guest) in [(1, first, EACH), (2, later, 2 * EACH)] {
        tracker.on_capacity(stated_net(state - guest, guest));
        let item = GuestItem::Instance(::engine::InstanceId(id));
        let ring = GuestItem::Channel(::engine::ChannelId(id));
        tracker.guest_bound([ring, item], guest - EACH);
        tracker.guest_held_by(item, pid);
        // The instance closed, its ring holds the chunks still.
        tracker.guest_closed([item], guest);
        assert_eq!(tracker.guest_chunks_of(pid), Some(EACH));
    }
    let ask = left + 1;
    let [mut one, mut two] = [first, later].map(|pid| {
        let (planner, tracker) = (Arc::clone(&planner), Arc::clone(&tracker));
        crate::rt::spawn(async move {
            loop {
                planner.wait_bind_room(pid, 1, ask, 0).await?;
                // The shard refuses it while both hold theirs.
                if tracker.guest_open() == EACH {
                    return Ok::<_, PlannerError>(());
                }
            }
        })
    });
    for _ in 0..PASSES {
        planner.plan();
        for _ in 0..16 {
            tokio::task::yield_now().await;
        }
    }
    let ended = (&mut two).now_or_never().expect("failed, not left waiting");
    let error = ended.unwrap().expect_err("no tier takes what it holds");
    assert!(matches!(error, PlannerError::TiersFull { .. }), "{error}");
    let said = error.to_string();
    assert!(said.contains(&format!("holds {}", EACH * LIST)), "{said}");
    assert!(
        said.contains(&format!("the {} pages", ask * LIST)),
        "{said}"
    );
    assert!((&mut one).now_or_never().is_none(), "the first waits on");
    // The later one's instance closes, and the shard states what it holds.
    tracker.on_capacity(stated_net(state - EACH, EACH));
    tracker.guest_closed([GuestItem::Channel(::engine::ChannelId(2))], 2 * EACH);
    assert_eq!(tracker.guest_chunks_of(later), None);
    planner.unregister(later);
    planner.pages_freed();
    for _ in 0..PASSES {
        planner.plan();
        for _ in 0..16 {
            tokio::task::yield_now().await;
        }
    }
    let served = one.now_or_never().expect("its room stands").unwrap();
    served.expect("bound");
    crate::store::vm::unregister_tracker(ENGINE);
}

/// A bind the shard refuses though the free chunks count for it, no other
/// process holding any: it is failed by name, for its client to ask again, in
/// the pass that finds no step for it, never left to a stall's clock. So is one
/// that asks more than stands free beside its own state, but for good: nobody
/// is left to move for it.
#[tokio::test(flavor = "current_thread")]
async fn a_bind_alone_refused_the_room_it_counts_fails_by_name_at_once() {
    for lacks in [0, 2] {
        refused_alone(lacks).await;
    }
}

/// What never fits an engine never fits it while another engine's device
/// refuses its pool memory; its own device refusing, it may yet.
#[tokio::test(flavor = "current_thread")]
async fn another_engines_refused_segment_is_no_reason_to_ask_again() {
    const OTHER: usize = 40;
    let other = Arc::new(VmTracker::new(64));
    other.on_capacity(::engine::CapacityUpdate {
        refused_at: Some(3),
        ..stated(64)
    });
    crate::store::vm::register_tracker(OTHER, other);
    refused_alone(3).await;
    let port = |engine| RegistryPool::new(0, engine, true);
    assert!(port(OTHER).device_refuses() && !port(OTHER + 1).device_refuses());
    crate::store::vm::unregister_tracker(OTHER);
    let alone = |refused| PlannerError::Hog {
        need: 2,
        held: 1,
        total: 2,
        refused,
    };
    assert_eq!(alone(true).code(), Some("tiers_full"));
    assert_eq!(alone(false).code(), Some("never_fits"));
}

/// An engine of its own whose shard placed `held` chunks for one process, the
/// rest of its `state` free.
struct Alone {
    engine: usize,
    planner: Arc<ResidencyPlanner>,
    pid: ProcessId,
    _residency: Arc<Mutex<ProcessResidency>>,
    state: u32,
}

fn alone_with_guest(engine: usize, held: u32) -> Alone {
    let tracker = Arc::new(VmTracker::new(64));
    let facts = crate::store::shared::tests::facts();
    let shared = Arc::new(Mutex::new(
        crate::store::shared::SharedPool::new(&facts).unwrap(),
    ));
    let state = shared.lock().unwrap().pool().free_chunks();
    let mut engines = vec![EngineStores::default(); engine];
    engines.push(EngineStores {
        shared: Some(shared),
        ..EngineStores::default()
    });
    let model = register_model_with_chunks(PAGE_TOKENS, &engines);
    crate::store::registry::with_kv_lock(&get(model, engine).kv, "test-attach-vm", |kv| {
        kv.attach_vm_tracker(Arc::clone(&tracker));
    });
    crate::store::vm::register_tracker(engine, Arc::clone(&tracker));
    let port = Arc::new(RegistryPool::new(model, engine, true).with_vm_swap_pages(4096));
    let planner = Arc::new(ResidencyPlanner::new(port as Arc<dyn PoolPort>));
    let (pid, _residency) = process(&planner);
    tracker.on_capacity(stated_net(state - held, held));
    let ring = GuestItem::Channel(::engine::ChannelId(1));
    tracker.guest_bound([ring], 0);
    tracker.guest_held_by(ring, pid);
    Alone {
        engine,
        planner,
        pid,
        _residency,
        state,
    }
}

/// A held fire asks more than its own process leaves of the pool, beside
/// another that waits on its client: its guest state is no other's to give, so it
/// fails for good, never for its client to ask again (an edit of eight
/// pictures asked 316 pages of the 296 its own 841 left).
#[tokio::test(flavor = "current_thread")]
async fn a_fire_past_what_its_own_guest_state_leaves_never_fits() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    const HELD: u32 = 6;
    let at = alone_with_guest(15, HELD);
    let (idle, _b) = process(&at.planner);
    at.planner
        .with_inner(|inner| inner.procs.get_mut(&idle).unwrap().idle = true);
    at.planner.arm_drain_task();
    let _fire = at.planner.fire_in_flight(at.pid);
    let held = at.planner.fire_held_for_room(at.pid);
    let short = ::engine::Error::Exhausted {
        resource: "chunks",
        wanted: u64::from(at.state - HELD + 1),
        available: u64::from(at.state - HELD),
    };
    let failed = || {
        at.planner
            .with_inner(|inner| inner.failed.get(&at.pid).copied())
    };
    for _ in 0..150 {
        held.refused(true, &short.to_string());
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        if failed().is_some() {
            break;
        }
    }
    let why = failed().expect("its fire is not tried for ever");
    assert_eq!(why.code(), Some("never_fits"), "{why}");
    crate::store::vm::unregister_tracker(at.engine);
}

async fn refused_alone(lacks: u32) {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    const HELD: u32 = 6;
    let at = alone_with_guest(11 + lacks as usize, HELD);
    let (engine, pid, state) = (at.engine, at.pid, at.state);
    let planner = Arc::clone(&at.planner);
    let short = ::engine::Error::GuestShort {
        runs: vec![(2, 1)],
        singles: 1,
        free: state - HELD,
        lacks,
    };
    let short = crate::store::bind::BindShort::of(&anyhow::Error::new(short)).unwrap();
    let (run, pieces, singles) = match lacks {
        0 => (1, 2, 1),
        _ => short.room(),
    };
    if lacks > 0 {
        let chunks = run * pieces + singles;
        assert_eq!(chunks, state - HELD + lacks, "past those free");
    }
    let bind = crate::rt::spawn({
        let planner = Arc::clone(&planner);
        async move {
            loop {
                if let Err(why) = planner.wait_bind_room(pid, run, pieces, singles).await {
                    return why;
                }
            }
        }
    });
    super::plan::PROGRESS_STRICT.with(|strict| strict.set(true));
    for _ in 0..PASSES {
        planner.plan();
        for _ in 0..16 {
            tokio::task::yield_now().await;
        }
    }
    super::plan::PROGRESS_STRICT.with(|strict| strict.set(false));
    let error = bind
        .now_or_never()
        .expect("failed, not left waiting")
        .unwrap();
    let code = if lacks == 0 {
        "tiers_full"
    } else {
        "never_fits"
    };
    assert_eq!(error.code(), Some(code), "{lacks} lacking: {error}");
    crate::store::vm::unregister_tracker(engine);
}

/// A bind whose runs stand by count, and which the shard refuses, sleeps in
/// that room and goes again as what holds the rest is given back: on each
/// statement of other room, and on a close of guest state that leaves every
/// count as it was (a part two shared left to one). With no pass asked for:
/// what is told by the shard and the lane alone wakes it.
#[tokio::test(flavor = "current_thread")]
async fn a_bind_refused_the_room_it_counts_goes_again_as_guest_state_closes() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    const ENGINE: usize = 10;
    let tracker = Arc::new(VmTracker::new(64));
    let facts = crate::store::shared::tests::facts();
    let shared = Arc::new(Mutex::new(
        crate::store::shared::SharedPool::new(&facts).unwrap(),
    ));
    let state = shared.lock().unwrap().pool().free_chunks();
    let mut engines = vec![EngineStores::default(); ENGINE];
    engines.push(EngineStores {
        shared: Some(shared),
        ..EngineStores::default()
    });
    let model = register_model_with_chunks(PAGE_TOKENS, &engines);
    crate::store::registry::with_kv_lock(&get(model, ENGINE).kv, "test-attach-vm", |kv| {
        kv.attach_vm_tracker(Arc::clone(&tracker));
    });
    crate::store::vm::register_tracker(ENGINE, Arc::clone(&tracker));
    let port = Arc::new(RegistryPool::new(model, ENGINE, true).with_vm_swap_pages(4096));
    let planner = Arc::new(ResidencyPlanner::new(port as Arc<dyn PoolPort>));
    planner.arm_drain_task();
    let (pid, _residency) = process(&planner);
    let hold = |guest: u32| tracker.on_capacity(stated_net(state - guest, guest));
    let ring = |id| GuestItem::Channel(::engine::ChannelId(id));
    hold(state / 2);
    tracker.guest_bound([ring(1), ring(2)], tracker.guest_open());
    let sent = Arc::new(std::sync::atomic::AtomicU32::new(0));
    let fits = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let bind = {
        let (planner, sent, fits) = (planner.clone(), sent.clone(), fits.clone());
        crate::rt::spawn(async move {
            loop {
                planner.wait_bind_room(pid, 3, 2, 1).await?;
                sent.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if fits.load(std::sync::atomic::Ordering::Relaxed) {
                    return Ok::<_, PlannerError>(());
                }
            }
        })
    };
    let settle = async || {
        for _ in 0..400 {
            tokio::task::yield_now().await;
        }
        sent.load(std::sync::atomic::Ordering::Relaxed)
    };
    let first = settle().await;
    assert!((1..=3).contains(&first), "sent {first} times, then asleep");
    assert_eq!(settle().await, first);
    hold(state / 2 - 4);
    let stated = settle().await;
    assert!(stated > first, "other room stated, and it slept on");
    tracker.guest_closed([ring(1)], tracker.guest_open());
    let closed = settle().await;
    assert!(closed > stated, "a ring closed, and it slept on");
    assert_eq!(settle().await, closed, "then asleep again");
    fits.store(true, std::sync::atomic::Ordering::Relaxed);
    tracker.guest_closed([ring(2)], tracker.guest_open());
    settle().await;
    bind.now_or_never().expect("bound").unwrap().expect("bound");
    planner.unregister(pid);
    crate::store::vm::unregister_tracker(ENGINE);
}

/// Another program holds the memory of the pool's last segments, and a burst
/// was granted its pages before the device refused one: more pages are out
/// than the pool then has. Where processes may be moved they are, for the
/// pages past it as for the head's own need. Where each has a fire held for
/// those very pages nobody is, and the device is asked for them beside the
/// need, so that one answer serves the burst once the memory comes free, not a
/// segment a second. Nobody fails.
#[tokio::test(flavor = "current_thread")]
async fn a_burst_granted_past_a_refused_segment_is_served() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    const WHOLE: u32 = 14;
    for (engine, refused, free_after, held) in [
        (16, 7, 30, false),
        (17, 5, 400, false),
        (18, 7, 30, true),
        (19, 5, 120, true),
    ] {
        let mut test_lane = crate::scheduler::worker::test_lane::TestLane::install(engine);
        let tracker = Arc::new(VmTracker::new(64));
        let facts = crate::store::shared::tests::facts();
        let shared = Arc::new(Mutex::new(
            crate::store::shared::SharedPool::new(&facts).unwrap(),
        ));
        let mut engines = vec![EngineStores::default(); engine];
        engines.push(EngineStores {
            shared: Some(shared),
            ..EngineStores::default()
        });
        let model = register_model_with_chunks(PAGE_TOKENS, &engines);
        crate::store::registry::with_kv_lock(&get(model, engine).kv, "test-attach-vm", |kv| {
            kv.attach_vm_tracker(Arc::clone(&tracker));
        });
        crate::store::vm::register_tracker(engine, Arc::clone(&tracker));
        let port = Arc::new(RegistryPool::new(model, engine, true).with_vm_swap_pages(4096));
        let planner = Arc::new(ResidencyPlanner::new(port.clone() as Arc<dyn PoolPort>));
        tracker.on_capacity(stated(WHOLE));
        test_clock::start();
        // Each holds a chunk's pages and more, and asks for its next.
        let mut lanes: Vec<_> = (0..6)
            .map(|_| {
                let (pid, residency) = kv_holder_on(&planner, model, engine, u64::from(2 * LIST));
                (pid, residency, None::<Ask<'_>>, 0u32)
            })
            .collect();
        let out = |at: u32| ::engine::CapacityUpdate {
            refused_at: (at < WHOLE).then_some(at),
            ..stated(at)
        };
        tracker.on_capacity(out(refused));
        assert!(port.device_out() > refused * LIST, "granted past it");
        // The shard has no chunk for some of what each was granted.
        let mut fires: Vec<_> = lanes
            .iter()
            .filter(|_| held)
            .map(|&(pid, ..)| planner.fire_held_for_room(pid))
            .collect();
        let (mut backed, mut asks_after) = (refused, 0);
        for beat in 0u32.. {
            assert!(
                beat < 900,
                "refused at {refused}, free after {free_after}, held {held}: {} wait for good; \
                 plan: {}",
                lanes.len(),
                head_end(&planner)
            );
            for (pid, _, slot, steps) in &mut lanes {
                let (planner, pid) = (&planner, *pid);
                let ask = slot.get_or_insert_with(|| {
                    Box::pin(async move {
                        loop {
                            planner.wait_resident(pid).await?;
                            let asked = planner.acquire(pid, pid, pages(1)).await?;
                            if matches!(asked, Acquired::Granted(_)) {
                                return Ok(asked);
                            }
                        }
                    })
                });
                if let Some(served) = ask.as_mut().now_or_never() {
                    let granted = served.unwrap_or_else(|why| {
                        panic!("refused at {refused}, free after {free_after}: beat {beat}: {why}")
                    });
                    // Its fire runs and lands on the page.
                    drop(planner.fire_in_flight(pid));
                    drop(granted);
                    (*slot, *steps) = (None, *steps + 1);
                }
            }
            lanes.retain(|(pid, residency, _, steps)| {
                if *steps == 4 {
                    planner.unregister(*pid);
                    let sets = std::mem::take(&mut residency.lock().unwrap().kv_working_sets);
                    let stores = get(model, engine);
                    crate::store::registry::with_kv_lock(&stores.kv, "test-ends", |kv| {
                        for (_, _, ws) in sets.into_keys() {
                            kv.release_working_set(ws, 0);
                        }
                    });
                    planner.pages_freed();
                }
                *steps < 4
            });
            if lanes.is_empty() {
                break;
            }
            if port.device_out() <= backed * LIST {
                fires.clear();
            }
            for _ in 0..8 {
                tokio::task::yield_now().await;
                test_lane.take();
            }
            for chunks in std::mem::take(&mut test_lane.asked) {
                if beat >= free_after && backed < WHOLE {
                    // One at least, then as many as leave the need free: the
                    // pages it had no chunk for hold none.
                    let free = port.device_stats().0 / LIST;
                    backed = (backed + chunks.saturating_sub(free).max(1)).min(WHOLE);
                    asks_after += 1;
                    tracker.on_capacity(out(backed));
                }
            }
            test_clock::advance(crate::policy::pressure::AGAIN);
            planner.tick();
        }
        assert!(asks_after <= 2, "{asks_after} asks for one burst");
        test_clock::stop();
        crate::store::vm::unregister_tracker(engine);
    }
}

/// Every process has a fire held for the pages a burst was granted past a
/// refused segment, one of them another fire behind it, and the memory never
/// comes back. One after another gives way, its fires given back, until the
/// rest have their pages; those run, and it comes back and runs too. All of it
/// within the stall's limit, the first at once: a fire that waits behind a held
/// one never has its process read as running. Nobody fails.
#[tokio::test(flavor = "current_thread")]
async fn fires_held_for_memory_that_stays_away_give_way_until_the_rest_run() {
    use super::in_flight::{FireBehindHeld, FireInFlight, RoomHeldFire};
    struct Fires {
        // Dropped in this order: a held one is never read as running.
        flying: Vec<FireInFlight>,
        behind: Vec<FireBehindHeld>,
        held: Option<RoomHeldFire>,
    }
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    const WHOLE: u32 = 14;
    for (engine, refused) in [(20, 7), (21, 5)] {
        let mut test_lane = crate::scheduler::worker::test_lane::TestLane::install(engine);
        let tracker = Arc::new(VmTracker::new(64));
        let facts = crate::store::shared::tests::facts();
        let shared = crate::store::shared::SharedPool::new(&facts).unwrap();
        let mut engines = vec![EngineStores::default(); engine];
        engines.push(EngineStores {
            shared: Some(Arc::new(Mutex::new(shared))),
            ..EngineStores::default()
        });
        let model = register_model_with_chunks(PAGE_TOKENS, &engines);
        crate::store::registry::with_kv_lock(&get(model, engine).kv, "test-attach-vm", |kv| {
            kv.attach_vm_tracker(Arc::clone(&tracker));
        });
        crate::store::vm::register_tracker(engine, Arc::clone(&tracker));
        let port = Arc::new(RegistryPool::new(model, engine, true).with_vm_swap_pages(4096));
        let planner = Arc::new(ResidencyPlanner::new(port.clone() as Arc<dyn PoolPort>));
        tracker.on_capacity(stated(WHOLE));
        test_clock::start();
        let mut lanes: Vec<_> = (0..6)
            .map(|at| {
                let (pid, residency) = kv_holder_on(&planner, model, engine, u64::from(2 * LIST));
                let fires = 1 + usize::from(at == 5);
                let fires = Fires {
                    flying: (0..fires).map(|_| planner.fire_in_flight(pid)).collect(),
                    behind: (1..fires).map(|_| planner.fire_behind_held(pid)).collect(),
                    held: Some(planner.fire_held_for_room(pid)),
                };
                (pid, residency, fires)
            })
            .collect();
        tracker.on_capacity(::engine::CapacityUpdate {
            refused_at: Some(refused),
            ..stated(refused)
        });
        assert!(port.device_out() > refused * LIST, "granted past it");
        let (began, mut first) = (crate::rt::Instant::now(), None);
        while !lanes.is_empty() {
            assert!(
                began.elapsed() < super::plan::STALL_LIMIT,
                "refused at {refused}: {} wait; plan: {}",
                lanes.len(),
                head_end(&planner)
            );
            for _ in 0..8 {
                tokio::task::yield_now().await;
                test_lane.take();
                for (pid, answer) in std::mem::take(&mut test_lane.give_backs) {
                    let of = lanes.iter_mut().find(|(of, ..)| *of == pid);
                    let went = of.map_or(0, |(.., fires)| {
                        let went = fires.flying.len();
                        fires.behind = (0..went).map(|_| planner.fire_behind_held(pid)).collect();
                        fires.held = None;
                        went
                    });
                    first.get_or_insert_with(|| began.elapsed());
                    let _ = answer.send(went);
                }
            }
            // The shard has a chunk for every page that is out: what is held
            // lands, and what was given back once its process is resident.
            let fits = port.device_out() <= refused * LIST;
            lanes.retain_mut(|(pid, residency, fires)| {
                assert!(
                    planner.with_inner(|inner| inner.procs.contains_key(pid)),
                    "refused at {refused}: one failed"
                );
                let resident = planner
                    .with_inner(|inner| inner.procs[pid].state == super::proc::Residency::Resident);
                if !fits || !resident {
                    return true;
                }
                *fires = Fires {
                    flying: Vec::new(),
                    behind: Vec::new(),
                    held: None,
                };
                planner.unregister(*pid);
                let sets = std::mem::take(&mut residency.lock().unwrap().kv_working_sets);
                crate::store::registry::with_kv_lock(&get(model, engine).kv, "test-ends", |kv| {
                    for (_, _, ws) in sets.into_keys() {
                        kv.release_working_set(ws, 0);
                    }
                });
                planner.pages_freed();
                false
            });
            test_clock::advance(crate::policy::pressure::AGAIN);
            planner.tick();
        }
        let first = first.expect("one gave way");
        assert!(first < std::time::Duration::from_secs(1), "{first:?}");
        test_clock::stop();
        crate::store::vm::unregister_tracker(engine);
    }
}

/// Pages gathered for a head lie alone in two chunks, half of each, when the
/// budget falls under what is held (a guest's state opened, the system's
/// pressure). Laid together they would fill one of them, and the budget lets
/// none be opened: they stay as they are.
#[test]
fn gathered_pages_stay_where_a_cut_budget_opens_no_chunk() {
    let tracker = Arc::new(VmTracker::new(64));
    let model = budgeted_model(&tracker, None);
    tracker.on_capacity(stated(4));
    let stores = get(model, 0);
    crate::store::registry::with_kv_lock(&stores.kv, "test-gathered", |kv| {
        kv_set_in(kv, u64::from(2 * LIST));
        let mut gathered = kv.reserve_device_pages(2 * LIST as usize).unwrap();
        let mut at = 0;
        let (kept, let_go) = std::mem::take(&mut gathered).into_iter().partition(|_| {
            at += 1;
            at % 2 == 0
        });
        kv.release_device_reservation(let_go);
        gathered = kept;
        tracker.on_capacity(stated(2));
        let mut before = gathered.clone();
        let mut after = kv.repack_reserved(gathered);
        before.sort_unstable();
        after.sort_unstable();
        assert_eq!(after, before);
        kv.release_device_reservation(after);
    });
}

/// Pages gathered for a chat that comes back lie strewn over every chunk, and
/// as they are laid together the budget is cut under them, between the look
/// and the take. They are free then, none lost and none counted twice; the
/// budget back, the chat gathers them again and is served.
#[tokio::test(flavor = "current_thread")]
async fn a_budget_cut_while_pages_are_laid_together_costs_no_page() {
    use super::proc::{PendingBind, Residency};
    use super::wait::WaitKind;
    const CHUNKS: u32 = 24;
    const GATHERS: u32 = 40;
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let tracker = Arc::new(VmTracker::new(64));
    let model = budgeted_model(&tracker, None);
    let port = Arc::new(RegistryPool::new(model, 0, true).with_vm_swap_pages(4096));
    tracker.on_capacity(stated(CHUNKS));
    let planner = Arc::new(ResidencyPlanner::new(port.clone() as Arc<dyn PoolPort>));
    planner.arm_drain_task();
    let (pid, _residency) = process(&planner);
    let stores = get(model, 0);
    let let_go = |sets: Vec<_>| {
        crate::store::registry::with_kv_lock(&stores.kv, "test-gone", |kv| {
            for ws in sets {
                kv.release_working_set(ws, kv.retired_through());
            }
        });
    };
    let out = || crate::store::registry::with_kv_lock(&stores.kv, "test-out", |kv| kv.pages_out());
    let gathered = || planner.with_inner(|inner| inner.accum.len() as u32);
    let (mut most, mut holes) = (Vec::new(), Vec::new());
    for _ in 0..CHUNKS {
        most.push(kv_set(model, 0, u64::from(LIST - 2)));
        holes.push(kv_set(model, 0, 2));
    }
    let_go(holes);
    planner.with_inner(|inner| {
        let proc = inner.procs.get_mut(&pid).unwrap();
        proc.state = Residency::Evicted;
        proc.bind_room = Some(PendingBind {
            singles: 0,
            run: 1,
            pieces: 12,
            pages: 12 * LIST,
        });
        inner.enqueue(
            pid,
            WaitKind::Restore {
                demand: pages(GATHERS),
            },
        );
    });
    planner.plan();
    assert_eq!(gathered(), GATHERS, "two to a chunk");
    let_go(most);
    let cut = Arc::clone(&tracker);
    crate::store::kv::REPACK_GAP.set(Some(Box::new(move || cut.on_capacity(stated(1)))));
    planner.pages_freed();
    planner.plan();
    assert!(crate::store::kv::REPACK_GAP.take().is_none(), "it was cut");
    assert_eq!(out(), gathered(), "what is out is what is gathered");
    assert!(out() <= LIST, "within the budget");
    tracker.on_capacity(stated(CHUNKS));
    for _ in 0..4 * PASSES {
        if planner
            .stats
            .restores
            .load(std::sync::atomic::Ordering::Relaxed)
            > 0
        {
            return;
        }
        assert_eq!(out(), gathered());
        planner.tick();
        tokio::task::yield_now().await;
    }
    panic!("served once the budget is back; {}", head_end(&planner));
}

/// The shard has less room than the runtime grants: every chat's next step is
/// held for room, one gave way, and its restore is refused for the others'
/// pages. They can only go with their fires taken back. The room goes round:
/// every chat runs all its steps and ends, with two moves a step at most. One
/// brought back is put out again before it stepped only where every other
/// there was brought back too and has not stepped: then one has to go.
#[tokio::test(flavor = "current_thread")]
async fn a_restore_refused_beside_held_fires_gets_its_room() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let mut refused = 0;
    // (chats, the shard's room in chunks: each chat holds two)
    for (chats, room) in [(3, 4), (4, 6), (5, 8), (6, 10), (3, 5), (4, 7), (5, 9)] {
        refused += the_room_goes_round(chats, room, 0).await;
    }
    assert!(refused > 20, "{refused} restores refused");
}

/// The same, each chat put out while its program waited for whole chunks at a
/// bind, on a pool that packs and is full of finished chats' cache, which lies
/// between the chats' pages in every chunk. The planner makes the chunks of
/// the cache and by packing, and the shard may still refuse the restore.
#[tokio::test(flavor = "current_thread")]
async fn a_refused_restore_that_wants_whole_chunks_gets_both() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let mut refused = 0;
    for (chats, room) in [(3, 4), (4, 6), (5, 8), (6, 10), (3, 5), (4, 7), (5, 9)] {
        for binds in [1, 4, 7] {
            refused += the_room_goes_round(chats, room, binds).await;
        }
    }
    assert!(refused > 60, "{refused} restores refused");
}

/// Runs a fleet of `chats` to its end on a shard with room for `room` chunks
/// of theirs, each chat put out owing a bind of `binds` single chunks. How
/// many restores the shard refused.
async fn the_room_goes_round(chats: u32, room: u32, binds: u32) -> usize {
    use crate::planner::proc::Residency;
    use crate::store::kv::working_set::{KvFireLease, KvWorkingSet};
    struct Chat {
        pid: ProcessId,
        set: KvWorkingSet,
        _residency: Arc<Mutex<ProcessResidency>>,
        held: Option<(crate::planner::RoomHeldFire, KvFireLease)>,
        steps: u32,
        /// The steps it had to run as it was last brought back.
        back: Option<u32>,
        was: Residency,
    }
    let mut refused = 0;
    let mut lane = crate::scheduler::worker::test_lane::TestLane::install(0);
    let tracker = Arc::new(VmTracker::new(64));
    let model = budgeted_model(&tracker, None);
    let port = Arc::new(RegistryPool::new(model, 0, true).with_vm_swap_pages(4096));
    let budget = 4 * chats + 2 * binds;
    tracker.on_capacity(stated(budget));
    let stores = get(model, 0);
    if binds > 0 {
        (stores.shared.as_ref().unwrap().lock().unwrap()).shard_packs_records();
    }
    let kv = |of: &mut dyn FnMut(&mut crate::store::kv::KvStore)| {
        crate::store::registry::with_kv_lock(&stores.kv, "test-fleet", |kv| of(kv));
    };
    let planner = Arc::new(ResidencyPlanner::new(port as Arc<dyn PoolPort>));
    planner.arm_drain_task();
    crate::rt::test_clock::start();
    let mut fleet: Vec<Chat> = (0..chats)
        .map(|_| {
            let ws = kv_set(model, 0, if binds > 0 { 0 } else { u64::from(2 * LIST) });
            let set = KvWorkingSet::new(model, 0, ws, PAGE_TOKENS);
            let (pid, residency) = process(&planner);
            (residency.lock().unwrap().kv_working_sets)
                .insert((model, 0, ws), set.suspend_handle());
            Chat {
                pid,
                set,
                _residency: residency,
                held: None,
                steps: 3,
                back: None,
                was: Residency::Resident,
            }
        })
        .collect();
    if binds > 0 {
        // Every chat's pages and cache in every chunk, until it is full.
        kv(&mut |kv| {
            let mut cache = Vec::new();
            for at in 0..2 * LIST {
                for chat in &fleet {
                    kv_grown(kv, chat.set.id, 1);
                }
                if at % 2 == 0 {
                    cache.push(idle_cache_tests::shared_set(kv, 9000 + at, chats));
                }
            }
            for ws in cache {
                kv.release_working_set(ws, kv.retired_through());
            }
        });
    }
    // Finished chats' cache takes all that stands free, in small sets.
    let mut token = 9100;
    let mut fill = || {
        kv(&mut |kv| {
            let mut cache = Vec::new();
            while kv.available_pages() > 0 {
                token += 1;
                let pages = (kv.available_pages() as u32).min(5);
                cache.push(idle_cache_tests::shared_set(kv, token, pages));
            }
            for ws in cache {
                kv.release_working_set(ws, kv.retired_through());
            }
        });
    };
    if binds > 0 {
        fill();
    }
    // It comes back only with its bind's chunks.
    let owes = |pid| {
        if binds > 0 {
            planner.with_inner(|inner| {
                inner.procs.get_mut(&pid).unwrap().bind_room =
                    Some(crate::planner::proc::PendingBind {
                        singles: binds,
                        run: 1,
                        pieces: 0,
                        pages: binds * LIST,
                    });
            });
        }
    };
    let idle = || {
        let mut pages = 0;
        kv(&mut |kv| pages = kv.reclaimable_cache_pages_now());
        pages
    };
    // One was put out for nobody who waits: it wants back at once.
    let put_out = planner.preempt_for_pin_debt(2 * LIST);
    assert_eq!(put_out.len(), 1);
    owes(put_out[0]);
    let (mut cached, mut gone) = (idle(), 0);
    for _ in 0..4 {
        tokio::task::yield_now().await;
    }
    let (mut landed, mut moves, mut back, mut filled) = (0, 0, 0, 0);
    for beat in 0.. {
        let at = format!("{chats} chats in {room} chunks, beat {beat}");
        assert!(
            beat < 600,
            "{at}, binds {binds}: {} stand, {landed} landed, {moves} moves; {}",
            fleet.len(),
            head_end(&planner)
        );
        let state = |pid| planner.with_inner(|inner| inner.procs[&pid].state);
        let stepped = |chat: &Chat| chat.back.is_none_or(|steps| chat.steps < steps);
        let others: Vec<ProcessId> = (fleet.iter())
            .filter(|chat| state(chat.pid) == Residency::Resident && stepped(chat))
            .map(|chat| chat.pid)
            .collect();
        for chat in &mut fleet {
            let now = state(chat.pid);
            if now == Residency::Evicting && chat.was == Residency::Resident {
                moves += 1;
                owes(chat.pid);
                assert!(
                    stepped(chat) || others.is_empty(),
                    "{at}: brought back and put out before its step, for one that had stepped"
                );
            }
            if now == Residency::Resident && chat.was != Residency::Resident {
                chat.back = Some(chat.steps);
                back += 1;
            }
            chat.was = now;
        }
        if binds > 0 {
            // For each that came back or waits, its bind's chunks and its
            // own pages' at most, a chat's cache going entire
            // ([`idle_cache_tests`]'s bound).
            let now = idle();
            gone += cached.saturating_sub(now);
            cached = now;
            let off = fleet.iter().filter(|chat| chat.was != Residency::Resident);
            let asks = back + off.count() as u32;
            let most = asks * (2 * (binds + 2) + 3) * LIST;
            assert!(gone <= most, "{at}: {gone} pages of cache for {asks} asks");
            // Others finish meanwhile: the next to come back finds it full.
            if back > filled {
                fill();
                (filled, cached) = (back, idle());
            }
        }
        let on_card = |fleet: &[Chat]| {
            2 * fleet
                .iter()
                .filter(|chat| state(chat.pid) != Residency::Evicted)
                .count() as u32
        };
        // (a chat on its way back counts: the shard would hold it)
        lane.pins_refused.clear();
        if on_card(&fleet) > room {
            for _ in 0..4 {
                lane.pins_refused.push_back(::engine::Error::Exhausted {
                    resource: "kv_pages",
                    wanted: 1,
                    available: 0,
                });
            }
        }
        let before = lane.pins_refused.len();
        lane.take();
        refused += before - lane.pins_refused.len();
        for (pid, answer) in std::mem::take(&mut lane.give_backs) {
            let chat = fleet.iter_mut().find(|chat| chat.pid == pid).unwrap();
            let took = usize::from(chat.held.take().is_some());
            let _ = answer.send(took);
        }
        let mut ended = None;
        let free = room.saturating_sub(on_card(&fleet));
        for (at, chat) in fleet.iter_mut().enumerate() {
            if state(chat.pid) != Residency::Resident {
                continue;
            }
            // (a step takes as much as its chat holds)
            if free >= 2 && beat % 3 == 0 {
                chat.held = None;
                drop(planner.fire_in_flight(chat.pid));
                landed += 1;
                chat.steps -= 1;
                if chat.steps == 0 {
                    ended = Some(at);
                    break;
                }
            } else if chat.held.is_none()
                && let Ok(lease) = chat.set.fire_lease()
            {
                chat.held = Some((planner.fire_held_for_room(chat.pid), lease));
            }
        }
        if let Some(at) = ended {
            let chat = fleet.remove(at);
            chat.set.release();
            planner.unregister(chat.pid);
            planner.pages_freed();
        }
        if fleet.is_empty() {
            break;
        }
        crate::rt::test_clock::advance(std::time::Duration::from_millis(50));
        planner.tick();
        for _ in 0..8 {
            tokio::task::yield_now().await;
        }
    }
    crate::rt::test_clock::stop();
    assert_eq!(landed, 3 * chats);
    // Each chat holds two chunks and a step takes two: with one other
    // there or none, up to two leave for a step, and none twice for one.
    assert!(moves <= 2 * landed, "{moves} moves for {landed} steps");
    refused
}

/// Two restores are refused at once beside held fires: one process gives way
/// for the shortage, not one for each. The restore it goes for is held for
/// nobody from then on, though it was put out for that very process before:
/// each held for the other, neither would come back.
#[tokio::test(flavor = "current_thread")]
async fn one_gives_way_for_restores_refused_at_once() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let _lane = crate::scheduler::worker::test_lane::TestLane::install(0);
    let tracker = Arc::new(VmTracker::new(64));
    let model = budgeted_model(&tracker, None);
    let port = Arc::new(RegistryPool::new(model, 0, true).with_vm_swap_pages(4096));
    tracker.on_capacity(stated(16));
    let planner = Arc::new(ResidencyPlanner::new(port as Arc<dyn PoolPort>));
    let fleet: Vec<_> = (0..4)
        .map(|_| kv_holder(&planner, model, u64::from(2 * LIST)))
        .collect();
    let [one, two, first, last] = [0, 1, 2, 3].map(|at: usize| fleet[at].0);
    // Both on their way back, the first of them put out for `last`, whose
    // request has ended and whose next fire is held.
    planner.with_inner(|inner| {
        for pid in [one, two] {
            inner.procs.get_mut(&pid).unwrap().state = crate::planner::proc::Residency::Evicted;
        }
        inner.procs.get_mut(&one).unwrap().evicted_for = Some(last);
    });
    let _held = [first, last].map(|pid| planner.fire_held_for_room(pid));
    assert!(planner.give_way(Some(one)));
    assert!(planner.give_way(Some(two)), "one gives way already");
    planner.with_inner(|inner| {
        assert_eq!(inner.evicting.keys().copied().collect::<Vec<_>>(), [last]);
        assert_eq!(inner.procs[&last].evicted_for, Some(one));
        assert_eq!(inner.procs[&one].evicted_for, None);
    });
}

/// A head's wait on something in flight is said as a planner bug only where
/// nothing was: not where the restore or the eviction it waited on ended
/// while the pass ran, whichever way it ended.
#[tokio::test(flavor = "current_thread")]
async fn a_move_that_ends_under_a_pass_was_in_flight() {
    use crate::planner::proc::Residency;
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let tracker = Arc::new(VmTracker::new(64));
    let model = budgeted_model(&tracker, None);
    let port = Arc::new(RegistryPool::new(model, 0, true).with_vm_swap_pages(4096));
    tracker.on_capacity(stated(8));
    let planner = Arc::new(ResidencyPlanner::new(port as Arc<dyn PoolPort>));
    // (a poke is the drain task's to answer, which gets no turn here)
    planner.arm_drain_task();
    let (moves, _moves) = kv_holder(&planner, model, u64::from(LIST));
    let (head, _head) = process(&planner);
    let key = planner.with_inner(|inner| {
        let demand = pages(1);
        inner.enqueue(head, crate::planner::wait::WaitKind::Restore { demand })
    });
    let put = |state| {
        planner.with_inner(|inner| inner.procs.get_mut(&moves).unwrap().state = state);
    };
    let said = |ends: &dyn Fn()| {
        let before = planner
            .stats
            .quiet_waits
            .load(std::sync::atomic::Ordering::Relaxed);
        planner.pass_began();
        ends();
        planner.plan_ended(key, "something in flight, not funded", false, &[]);
        planner
            .stats
            .quiet_waits
            .load(std::sync::atomic::Ordering::Relaxed)
            - before
    };
    put(Residency::Restoring);
    assert_eq!(said(&|| planner.report_restored(moves)), 0);
    put(Residency::Restoring);
    assert_eq!(said(&|| planner.requeue_restore(moves)), 0);
    put(Residency::Evicting);
    let freed = RsUnits::default();
    assert_eq!(said(&|| planner.report_evicted(moves, LIST, freed)), 0);
    put(Residency::Evicting);
    assert_eq!(said(&|| planner.eviction_failed(moves)), 0);
    // A fire that waits at a bind is in flight no more.
    let fire = planner.fire_in_flight(moves);
    assert_eq!(said(&|| planner.set_bind_waiting(moves, true)), 0);
    planner.set_bind_waiting(moves, false);
    drop(fire);
    // One that left, and what it held once its last hold drops.
    let hold = std::cell::RefCell::new(planner.departure(moves));
    let _fire = planner.fire_in_flight(moves);
    assert_eq!(said(&|| planner.unregister(moves)), 0);
    planner.with_inner(|inner| assert!(inner.evicting.contains_key(&moves)));
    assert_eq!(said(&|| drop(hold.take())), 0);
    // One that left with nothing held: its fire goes with it.
    let (bare, _bare) = process(&planner);
    let _fires = planner.fire_in_flight(bare);
    assert_eq!(said(&|| planner.unregister(bare)), 0);
    planner.with_inner(|inner| assert!(inner.nothing_in_flight()));
    assert_eq!(said(&|| {}), 1, "nothing was in flight at all");
}

/// The same of a fire, at whatever point of its landing the pass looks: read
/// between the fire's leaving the book and the count of those landed, it was
/// said as a planner bug.
#[tokio::test(flavor = "current_thread")]
async fn a_fire_that_lands_as_a_pass_ends_was_in_flight() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    const ROUNDS: usize = 20_000;
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let tracker = Arc::new(VmTracker::new(64));
    let model = budgeted_model(&tracker, None);
    let port = Arc::new(RegistryPool::new(model, 0, true).with_vm_swap_pages(4096));
    let planner = Arc::new(ResidencyPlanner::new(port as Arc<dyn PoolPort>));
    planner.arm_drain_task();
    let (fires, _fires) = process(&planner);
    let (head, _head) = process(&planner);
    let key = planner.with_inner(|inner| {
        let demand = pages(1);
        inner.enqueue(head, crate::planner::wait::WaitKind::Restore { demand })
    });
    let (send, lands) = std::sync::mpsc::channel::<crate::planner::FireInFlight>();
    let (begun, landed) = (AtomicUsize::new(0), AtomicUsize::new(0));
    std::thread::scope(|scope| {
        scope.spawn(|| {
            for fire in lands {
                begun.fetch_add(1, Ordering::AcqRel);
                drop(fire);
                landed.fetch_add(1, Ordering::AcqRel);
            }
        });
        for round in 1..=ROUNDS {
            let fire = planner.fire_in_flight(fires);
            planner.pass_began();
            send.send(fire).unwrap();
            while begun.load(Ordering::Acquire) < round {
                std::hint::spin_loop();
            }
            // (each round looks a little later into the landing)
            for _ in 0..round % 64 {
                std::hint::spin_loop();
            }
            planner.plan_ended(key, "something in flight, not funded", false, &[]);
            while landed.load(Ordering::Acquire) < round {
                std::hint::spin_loop();
            }
        }
        drop(send);
    });
    assert_eq!(planner.stats.quiet_waits.load(Ordering::Relaxed), 0);
}

/// A chat put out for another and what it had, with the other's answer going
/// on: a fire of its always ahead of the last.
struct Pair {
    planner: Arc<ResidencyPlanner>,
    lane: crate::scheduler::worker::test_lane::TestLane,
    runs: (ProcessId, Arc<Mutex<ProcessResidency>>),
    out: (ProcessId, Arc<Mutex<ProcessResidency>>),
    ahead: Option<crate::planner::FireInFlight>,
    _record: Option<Acquired>,
}

impl Pair {
    /// On `room` chunks, a record of one more than `record` of them held there.
    fn new(room: u32, record: Option<u32>) -> Pair {
        let lane = crate::scheduler::worker::test_lane::TestLane::install(0);
        let tracker = Arc::new(VmTracker::new(64));
        let model = budgeted_model(&tracker, record);
        let port = Arc::new(RegistryPool::new(model, 0, true).with_vm_swap_pages(4096));
        tracker.on_capacity(stated(room));
        let planner = Arc::new(ResidencyPlanner::new(port as Arc<dyn PoolPort>));
        planner.arm_drain_task();
        let runs = kv_holder(&planner, model, u64::from(2 * LIST));
        let out = kv_holder(&planner, model, u64::from(2 * LIST));
        let ahead = Some(planner.fire_in_flight(runs.0));
        let record = record.map(|_| {
            let taken = planner.acquire(runs.0, runs.0, one_record()).now_or_never();
            taken.expect("room for it").expect("granted")
        });
        Pair {
            planner,
            lane,
            runs,
            out,
            ahead,
            _record: record,
        }
    }

    fn put_out(&self) {
        assert_eq!(self.planner.preempt_for_pin_debt(2 * LIST), [self.out.0]);
        self.planner.with_inner(|inner| {
            inner.procs.get_mut(&self.out.0).unwrap().evicted_for = Some(self.runs.0);
        });
    }

    /// Whether it is back within `looks`, the other's steps landing.
    async fn is_back(&mut self, looks: usize) -> bool {
        for _ in 0..looks {
            self.lane.take();
            for _ in 0..4 {
                tokio::task::yield_now().await;
            }
            let state = |pid| self.planner.with_inner(|inner| inner.procs[&pid].state);
            if state(self.out.0) == crate::planner::proc::Residency::Resident {
                return true;
            }
            let next = self.planner.fire_in_flight(self.runs.0);
            drop(self.ahead.replace(next));
            self.planner.tick();
        }
        false
    }
}

/// A chat put out for another comes back once there is room for both, though
/// the other's answer goes on; put out for the same one again, it waits till
/// that has ended, so the two swap once. Without room for both it waits.
#[tokio::test(flavor = "current_thread")]
async fn a_chat_put_out_comes_back_beside_a_long_answer_once() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let mut pair = Pair::new(24, None);
    pair.put_out();
    assert!(pair.is_back(5).await, "with room for both and more");
    // It runs, and is put out for the same one again.
    drop(pair.planner.fire_in_flight(pair.out.0));
    pair.put_out();
    assert!(!pair.is_back(200).await, "a pair swaps once");
    pair.ahead = None;
    pair.planner.set_idle(pair.runs.0, true);
    pair.planner.pages_freed();
    assert!(pair.is_back(5).await, "the other's answer has ended");
    // The other's next answer: once again beside it, and once only.
    pair.planner.set_idle(pair.runs.0, false);
    for once in [true, false] {
        pair.ahead = Some(pair.planner.fire_in_flight(pair.runs.0));
        drop(pair.planner.fire_in_flight(pair.out.0));
        pair.put_out();
        assert_eq!(pair.is_back(50).await, once, "a swap for each answer");
    }
    let (out, runs) = (pair.out.0, pair.runs.0);
    let noted = || (pair.planner).with_inner(|inner| inner.procs[&out].back_beside.clone());
    assert_eq!(noted(), [runs]);
    pair.planner.unregister(runs);
    assert!(noted().is_empty(), "the other gone, it is not kept");
    (pair.planner).with_inner(|inner| inner.procs.get_mut(&out).unwrap().back_beside = vec![runs]);
    pair.planner.set_idle(out, true);
    assert!(noted().is_empty(), "nor past its own answer");

    // Room for what it had, and not for the other's next step: a small card,
    // or a record that takes the rest of a larger one.
    for (room, record) in [(4, None), (24, Some(19))] {
        let mut pair = Pair::new(room, record);
        pair.put_out();
        assert!(!pair.is_back(50).await, "no room for both");
        let fits = (pair.planner).with_inner(|inner| inner.procs[&pair.out.0].fits_beside);
        assert!(!fits, "{room} chunks, a record of {record:?}");
    }
}

/// Another program holds the memory of the pool's last chunk, and the card
/// refuses it under the flush that places twelve fresh prompts, granted before
/// that was known: one of them gives way, and the rest fit. Asked room for
/// though it was away, that one's pages kept every flush refused, and chat
/// after chat gave way. Back, it finds its pages placed anew.
#[tokio::test(flavor = "current_thread")]
async fn one_gives_way_where_the_card_refuses_what_was_granted() {
    use crate::planner::proc::Residency;
    use crate::store::kv::working_set::KvWorkingSet;
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let mut lane = crate::scheduler::worker::test_lane::TestLane::install(0);
    let tracker = Arc::new(VmTracker::new(64));
    let model = budgeted_model(&tracker, None);
    let port = Arc::new(RegistryPool::new(model, 0, true).with_vm_swap_pages(4096));
    tracker.on_capacity(stated(24));
    let planner = Arc::new(ResidencyPlanner::new(port as Arc<dyn PoolPort>));
    planner.arm_drain_task();
    crate::rt::test_clock::start();
    let none = HashSet::new();
    let (mut shard, card) = crate::store::vm::tests::open_card((24 * LIST) as usize);
    let (old, _residency) = kv_holder(&planner, model, u64::from(12 * LIST));
    tracker.flush_pending_ops(&mut shard, &none).unwrap();
    // Twelve prompts of a chunk, each with a step submitted.
    let fresh: Vec<_> = (0..12)
        .map(|_| {
            let set = KvWorkingSet::new(model, 0, kv_set(model, 0, u64::from(LIST)), PAGE_TOKENS);
            let (pid, residency) = process(&planner);
            (residency.lock().unwrap().kv_working_sets)
                .insert((model, 0, set.id), set.suspend_handle());
            (pid, set, residency)
        })
        .collect();
    let mut held = std::collections::HashMap::new();
    let olds = planner.fire_held_for_room(old);
    card.lock().unwrap().room = (23 * LIST) as usize;
    lane.shard = Some((Arc::clone(&tracker), shard));

    let away = || -> Vec<ProcessId> {
        planner.with_inner(|inner| {
            let out = |pid: &ProcessId| inner.procs[pid].state != Residency::Resident;
            fresh.iter().map(|chat| chat.0).filter(out).collect()
        })
    };
    let mut placed = false;
    for _ in 0..60 {
        lane.take();
        for (pid, answer) in std::mem::take(&mut lane.give_backs) {
            let _ = answer.send(usize::from(held.remove(&pid).is_some()));
        }
        let (_, shard) = lane.shard.as_mut().unwrap();
        placed = tracker.flush_pending_ops(shard, &none).is_ok();
        if placed {
            break;
        }
        // The refusal states what the pool then has.
        tracker.on_capacity(::engine::CapacityUpdate {
            refused_at: Some(23),
            ..stated(23)
        });
        for (pid, set, _) in &fresh {
            if !away().contains(pid)
                && !held.contains_key(pid)
                && let Ok(lease) = set.fire_lease()
            {
                held.insert(*pid, (planner.fire_held_for_room(*pid), lease));
            }
        }
        crate::rt::test_clock::advance(std::time::Duration::from_millis(50));
        planner.tick();
        for _ in 0..8 {
            tokio::task::yield_now().await;
        }
    }
    let gave_way = away().len();

    // The older chat ends: the one put out comes back, its pages with it.
    held.clear();
    drop(olds);
    planner.unregister(old);
    tracker.on_capacity(stated(36));
    card.lock().unwrap().room = (36 * LIST) as usize;
    planner.pages_freed();
    for _ in 0..20 {
        lane.take();
        planner.tick();
        for _ in 0..8 {
            tokio::task::yield_now().await;
        }
    }
    crate::rt::test_clock::stop();
    let still = away().len();
    let out = get(model, 0).kv.lock().pages_out() as usize;
    let on_card = card.lock().unwrap().held.len();
    for (_, set, _) in &fresh {
        set.release();
    }
    assert!(placed, "{gave_way} gave way, and no step went");
    assert_eq!(gave_way, 1, "one chunk was short");
    assert_eq!((still, on_card), (0, out));
}

/// Sets that grow, fork, are put out, brought back and let go in any order,
/// over a card whose room moves, flushes refused in the middle of a batch
/// among them. Whenever what is out fits the card, a flush goes; the card then
/// holds just what is out, every page of a running set among it, and no page
/// once written is ever let go under a set that maps it.
#[test]
fn what_is_out_and_what_the_card_holds_agree_in_any_order() {
    use crate::store::kv::page_table::{KvPageBacking, WorkingSetId};
    let (mut refused, mut anew, mut failed) = (0, 0, 0);
    for seed in 0..300 {
        let mut rng = Rng(seed * 7919 + 1);
        let tracker = Arc::new(VmTracker::new(64));
        let model = budgeted_model(&tracker, None);
        tracker.on_capacity(stated(24));
        let (mut shard, card) = crate::store::vm::tests::open_card(40);
        let stores = get(model, 0);
        let kv = &mut *stores.kv.lock();
        let mut sets: Vec<(WorkingSetId, bool)> = Vec::new();
        let mut written: HashSet<u32> = HashSet::new();
        for step in 0..120 {
            let at = format!("seed {seed}, step {step}");
            let pick = rng.next(sets.len().max(1) as u64) as usize;
            let mut went = false;
            match (rng.next(9), sets.get(pick).copied()) {
                (0 | 1, _) if kv.available_pages() > 8 => {
                    sets.push((kv_set_in(kv, 1 + rng.next(6)), false));
                }
                (2, Some((ws, false))) if kv.available_pages() > 8 => {
                    kv_grown(kv, ws, 1 + rng.next(2));
                }
                (3, Some((ws, false))) => sets.push((kv.fork(ws).unwrap(), false)),
                (4, Some((ws, false))) => {
                    kv.vm_suspend(&HashSet::from([ws]));
                    sets[pick].1 = true;
                }
                (5, Some((ws, true))) => {
                    let of = HashSet::from([ws]);
                    let away = kv.swapped_page_count(&of).unwrap();
                    let Some(mut granted) = kv.reserve_device_pages(away) else {
                        continue;
                    };
                    let (txn, pins) = kv.vm_prepare_restore(&of, &mut granted).unwrap();
                    let names = |id: &u32| tracker.is_unplaced(::engine::wire::PageKind::Kv, *id);
                    anew += (pins.iter())
                        .filter(|op| match op {
                            ::engine::wire::ShardMutation::PinPages { pages, .. } => {
                                pages.iter().any(names)
                            }
                            _ => false,
                        })
                        .count();
                    match tracker.apply_vm_pins(&mut shard, pins) {
                        Ok(()) => {
                            kv.vm_commit_restore(txn);
                            sets[pick].1 = false;
                            went = true;
                        }
                        Err(::engine::Error::Exhausted { .. }) => {
                            failed += 1;
                            kv.vm_abort_restore(txn);
                        }
                        Err(error) => panic!("{at}: {error}"),
                    }
                }
                (6, Some((ws, _))) => {
                    kv.release_working_set(ws, kv.retired_through());
                    sets.remove(pick);
                }
                (7, _) => card.lock().unwrap().room = 10 + rng.next(50) as usize,
                _ => match tracker.flush_pending_ops(&mut shard, &HashSet::new()) {
                    Ok(_) => went = true,
                    Err(_) => {
                        refused += 1;
                        let room = card.lock().unwrap().room;
                        assert!(kv.pages_out() as usize > room, "{at}: refused, and it fits");
                    }
                },
            }
            let mut mapped = HashSet::new();
            let mut running = HashSet::new();
            for &(ws, away) in &sets {
                let (pin, set) = kv.export(ws).unwrap();
                for page in &set.pages {
                    let KvPageBacking::Resident(id) = page.backing else {
                        panic!("{at}: not a device page");
                    };
                    mapped.insert(id.0);
                    if !away {
                        running.insert(id.0);
                    }
                }
                kv.release_reader(pin);
            }
            written.retain(|id| mapped.contains(id));
            let card = card.lock().unwrap();
            let held: HashSet<u32> = card.held.iter().map(|&(_, id)| id).collect();
            let below: HashSet<u32> = card.below.iter().map(|&(_, id)| id).collect();
            if went {
                assert_eq!(held.len(), kv.pages_out() as usize, "{at}");
                assert!(running.is_subset(&held), "{at}: a running set's page");
                written.extend(&running);
            }
            for id in &written {
                assert!(held.contains(id) || below.contains(id), "{at}: {id} lost");
            }
        }
    }
    assert!(
        refused > 100 && anew > 100 && failed > 50,
        "{refused} flushes refused, {anew} returns allocate, {failed} returns fail"
    );
}

/// A chat with a record, put out as its bind waited for chunks, comes back at
/// once where the room is just what it takes: a chunk of pages, two of its
/// record, seven of its bind. The record counted twice, it waited for two
/// chunks more, alone on the device, and failed at the stall's limit. A chunk
/// short of it, it waits.
#[tokio::test(flavor = "current_thread")]
async fn a_chat_with_a_record_comes_back_for_its_bind_in_just_the_room_it_takes() {
    use crate::planner::proc::{PendingBind, Residency};
    use crate::planner::wait::WaitKind;
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    const BIND: u32 = 7;
    let demand = Demand {
        kv_pages: LIST,
        ..one_record()
    };
    for (room, served) in [(9, false), (10, true), (11, true), (12, true)] {
        let _lane = crate::scheduler::worker::test_lane::TestLane::install(0);
        let tracker = Arc::new(VmTracker::new(64));
        // The pool itself has little more than that, as the budget says.
        let mut facts = crate::store::shared::tests::facts();
        (facts.total_chunks, facts.segment_chunks) = (room + 2, room + 2);
        let model = budgeted_model_of(facts, &tracker, Some(1));
        tracker.on_capacity(stated(room));
        let port = Arc::new(RegistryPool::new(model, 0, true).with_vm_swap_pages(4096));
        assert_eq!(port.rs_as_pages(demand.rs), 2 * LIST);
        let planner = Arc::new(ResidencyPlanner::new(port as Arc<dyn PoolPort>));
        planner.arm_drain_task();
        let (pid, _residency) = process(&planner);
        planner.with_inner(|inner| {
            let proc = inner.procs.get_mut(&pid).unwrap();
            proc.state = Residency::Evicted;
            proc.bind_room = Some(PendingBind {
                singles: BIND,
                run: 1,
                pieces: 0,
                pages: BIND * LIST,
            });
            inner.enqueue(pid, WaitKind::Restore { demand });
        });
        planner.plan();
        for _ in 0..PASSES {
            tokio::task::yield_now().await;
            planner.tick();
        }
        let back = (planner.stats.restores).load(std::sync::atomic::Ordering::Relaxed) > 0;
        assert_eq!(back, served, "{room} chunks; {}", head_end(&planner));
    }
}

/// Room for its bind and not yet for its record, which is the larger: the
/// chat beside it that holds enough is put out at once, for the record too,
/// and not once a pass has ended with no step found.
#[tokio::test(flavor = "current_thread")]
async fn a_neighbour_makes_room_for_a_returning_chats_record() {
    use crate::planner::proc::{PendingBind, Residency};
    use crate::planner::wait::WaitKind;
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let _lane = crate::scheduler::worker::test_lane::TestLane::install(0);
    let tracker = Arc::new(VmTracker::new(64));
    let mut facts = crate::store::shared::tests::facts();
    (facts.total_chunks, facts.segment_chunks) = (12, 12);
    // Seven chunks of record, one of pages, one of bind; three stand free.
    let model = budgeted_model_of(facts, &tracker, Some(6));
    tracker.on_capacity(stated(10));
    let port = Arc::new(RegistryPool::new(model, 0, true).with_vm_swap_pages(4096));
    assert_eq!(port.rs_as_pages(one_record().rs), 7 * LIST);
    let planner = Arc::new(ResidencyPlanner::new(port as Arc<dyn PoolPort>));
    planner.arm_drain_task();
    let (head, _residency) = process(&planner);
    let (beside, _residency) = kv_holder(&planner, model, u64::from(7 * LIST));
    planner.with_inner(|inner| {
        let proc = inner.procs.get_mut(&head).unwrap();
        proc.state = Residency::Evicted;
        proc.bind_room = Some(PendingBind {
            singles: 1,
            run: 1,
            pieces: 0,
            pages: LIST,
        });
        let demand = Demand {
            kv_pages: LIST,
            ..one_record()
        };
        inner.enqueue(head, WaitKind::Restore { demand });
    });
    planner.plan();
    let state = planner.with_inner(|inner| inner.procs[&beside].state);
    assert_ne!(state, Residency::Resident, "{}", head_end(&planner));
    let forced = &planner.stats.forced_passes;
    assert_eq!(forced.load(std::sync::atomic::Ordering::Relaxed), 0);
}
