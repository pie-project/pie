//! The state pool's seats: one fixed set a process, none kept back for the
//! lanes a fire may run; a fork's copy-on-write set is asked for by the fire
//! that writes it, and seats no one else while it is held.

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use futures::FutureExt;

use crate::inferlet::process::ordered::{OrderedPermit, OrderedSemaphore};
use crate::inferlet::process::residency::{ProcessResidency, register_residency};
use crate::inferlet::process::{Seat, take_seat};
use crate::store::kv::page_table::PhysicalKvPageId;
use crate::store::registry::Stores;
use crate::store::rs::{RsGeometry, RsUnits, RsWorkingSetId};

use super::grant::Demand;
use super::pool::{ChunkStats, PoolPort, RegistryPool};
use super::{PlannerError, ProcessId, ResidencyPlanner};

const GEOMETRY: RsGeometry = RsGeometry {
    state_size: 64,
    buffer_page_tokens: 4,
};

/// A working set whose state holds a record of its own.
fn written(stores: &Stores) -> RsWorkingSetId {
    let mut rs = stores.rs.lock().unwrap();
    let ws = rs.create_working_set(GEOMETRY);
    let prepared = rs.prepare_group(ws, true, false, None, None, None).unwrap();
    let published = rs.publish_prepared(prepared).unwrap();
    rs.settle(published);
    ws
}

/// A process of `model` whose residency names `sets`, registered with
/// `planner`; the residency is kept so the sets stay its own.
fn process(
    planner: &ResidencyPlanner,
    model: usize,
    sets: &[RsWorkingSetId],
) -> (ProcessId, Arc<std::sync::Mutex<ProcessResidency>>) {
    let pid = ProcessId::new_v4();
    let residency = Arc::new(std::sync::Mutex::new(ProcessResidency::default()));
    residency
        .lock()
        .unwrap()
        .rs_working_sets
        .extend(sets.iter().map(|&ws| (model, 0, ws)));
    register_residency(pid, Arc::downgrade(&residency));
    planner.register(pid);
    (pid, residency)
}

fn one_slot() -> Demand {
    Demand {
        kv_pages: 0,
        rs: RsUnits {
            slots: 1,
            ..RsUnits::default()
        },
    }
}

#[tokio::test(flavor = "current_thread")]
async fn allocation_waits_for_room_for_both_state_buffers() {
    use super::proc::{PendingBind, Residency};
    use super::wait::WaitKind;
    use crate::store::{registry, shared};

    let _schedule = crate::policy::schedule::TEST_LOCK.write().await;
    let mut shared =
        shared::SharedPool::new(&shared::tests::windowed::hybrid_facts(), 256).unwrap();
    let window = shared.window_buffer().unwrap();
    let count = u64::from(shared.pool().free_chunks() - 1) * u64::from(window.slots_per_chunk);
    let held = shared.take_refs(window.pool, count).unwrap();
    let pages = shared.list().unwrap().slots_per_chunk;
    let shared = Arc::new(std::sync::Mutex::new(shared));
    let engines = [registry::EngineStores {
        shared: Some(shared.clone()),
        ..Default::default()
    }];
    let model = registry::register_model_with_chunks(16, &engines);
    let port = Arc::new(RegistryPool::new(model, 0, true));
    let planner = Arc::new(ResidencyPlanner::new(port));
    let pid = ProcessId::new_v4();
    planner.register(pid);
    planner.note_admitted(pid);
    let mut need = Demand {
        kv_pages: 0,
        rs: RsUnits {
            wbuf: 1,
            ..RsUnits::of(0, 2)
        },
    };
    let fire = planner.fire_in_flight(pid);
    let mut request = std::pin::pin!(planner.acquire(pid, pid, need));
    assert!(request.as_mut().now_or_never().is_none());
    shared.lock().unwrap().give_refs(window.pool, &held[..1]);
    assert!(matches!(
        request.as_mut().now_or_never(),
        Some(Ok(super::Acquired::Granted(_)))
    ));
    drop(fire);
    need.rs.pages += 1;
    need.rs.wbuf += 1;
    planner.with_inner(|inner| {
        let proc = inner.procs.get_mut(&pid).unwrap();
        proc.state = Residency::Evicted;
        proc.bind_room = Some(PendingBind {
            run: 1,
            pieces: 1,
            singles: 0,
            pages,
        });
        inner.enqueue(pid, WaitKind::Restore { demand: need });
    });
    assert_eq!(planner.victim_set().unwrap().deficit.pages, 2 * pages);
    shared.lock().unwrap().give_refs(window.pool, &held[1..]);
}

/// A fork whose copy the pool can never hold beside what its process holds
/// is refused by name, not left waiting.
#[tokio::test(flavor = "current_thread")]
async fn a_fork_the_pool_can_never_copy_is_refused_by_name() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let model = crate::store::registry::register_model(16, &[4], &[1]);
    let stores = crate::store::registry::get(model, 0);
    let planner = Arc::new(ResidencyPlanner::new(Arc::new(RegistryPool::new(
        model, 0, false,
    ))));
    let a = written(&stores);
    let child = stores.rs.lock().unwrap().fork(a).unwrap();
    let (pa, _ra) = process(&planner, model, &[a, child]);
    assert!(planner.admit(pa).now_or_never().is_some());
    planner.note_admitted(pa);
    let error = crate::rt::time::timeout(
        std::time::Duration::from_secs(60),
        planner.acquire(pa, pa, one_slot()),
    )
    .await
    .expect("refused, not left waiting")
    .err()
    .expect("a one-set pool its parent holds cannot copy the fork");
    assert!(
        matches!(
            error,
            PlannerError::RsHog { need, held, total }
                if need.slots == 1 && held.slots == 1 && total.slots == 1
        ),
        "{error}"
    );
}

/// A state pool whose backed slots rise as the governor's walk maps more,
/// with no set of its own held.
struct GrowingPool {
    slots: AtomicU32,
    /// Tiers sweeps that reached the store.
    sweeps: AtomicU32,
}

impl PoolPort for GrowingPool {
    fn chunk_stats(&self) -> ChunkStats {
        let slots = self.slots.load(Ordering::SeqCst);
        let units = RsUnits {
            slots,
            ..RsUnits::default()
        };
        ChunkStats {
            pages: (0, 0),
            rs: (units, units),
        }
    }
    fn host_stats(&self) -> (u32, u32) {
        (0, 0)
    }
    fn disk_stats(&self) -> (u32, u32) {
        (0, 0)
    }
    fn rs_host_stats(&self) -> (RsUnits, RsUnits) {
        Default::default()
    }
    fn reclaim_idle(&self, _: super::pool::IdleShort) -> super::pool::IdleReclaim {
        super::pool::IdleReclaim::default()
    }
    fn reclaimable_idle(&self) -> u32 {
        0
    }
    fn idle_below_device(&self) -> (u32, u32) {
        (0, 0)
    }
    fn suspend_capable(&self) -> bool {
        false
    }
    fn locus(&self) -> (usize, usize) {
        (usize::MAX, 0)
    }
    fn reserve_device(&self, _count: u32) -> Option<Vec<PhysicalKvPageId>> {
        None
    }
    fn reserve_device_up_to(&self, _count: u32) -> Vec<PhysicalKvPageId> {
        Vec::new()
    }
    fn release_device(&self, _pages: Vec<PhysicalKvPageId>) {}
    fn reserve_rs(&self, _need: RsUnits) -> Option<crate::store::rs::RsGrant> {
        None
    }
    fn release_rs(&self, _grant: crate::store::rs::RsGrant) {}
    fn reclaim_sharing(&self, _working_sets: &[RsWorkingSetId]) -> usize {
        0
    }
    fn prepare_sweep(
        &self,
        _keep: &std::collections::HashSet<crate::store::kv::page_table::WorkingSetId>,
        _room: usize,
        _order: &[(crate::store::kv::page_table::WorkingSetId, u64)],
        _wanted: usize,
    ) -> Option<crate::store::kv::KvResidencyTxn> {
        None
    }
    fn prepare_demote_now(&self) -> Option<crate::store::kv::KvResidencyTxn> {
        None
    }
    fn drop_disallowed(&self) -> usize {
        self.sweeps.fetch_add(1, Ordering::SeqCst);
        0
    }
    fn prepare_demote(&self, _room: usize) -> Option<crate::store::kv::KvResidencyTxn> {
        None
    }
}

/// A tiers sweep asked off the runtime (a table installed on the policy
/// port's thread) is not lost: the next plan, on the runtime, runs it.
#[test]
fn a_tiers_sweep_asked_off_the_runtime_runs_at_the_next_plan() {
    use std::collections::HashMap;
    let _schedule = crate::policy::schedule::TEST_LOCK.blocking_write();
    let pool = Arc::new(GrowingPool {
        slots: AtomicU32::new(1),
        sweeps: AtomicU32::new(0),
    });
    let planner = Arc::new(ResidencyPlanner::new(pool.clone() as Arc<dyn PoolPort>));
    let owner = ProcessId::new_v4();
    crate::policy::retention::install(Some(
        crate::policy::retention::Table::new(HashMap::new(), None)
            .with_tiers(HashMap::from([(owner, vec![(None, 0b010)])]), None),
    ));
    planner.sweep_tiers();
    assert_eq!(
        pool.sweeps.load(Ordering::SeqCst),
        0,
        "no runtime: nothing moved yet"
    );
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(async { planner.plan() });
    assert_eq!(pool.sweeps.load(Ordering::SeqCst), 1, "the plan ran it");
    crate::policy::retention::install(None);
}

/// A device-only pool (no host tier, no disk tier) serves: a process is
/// seated and given pages.
#[tokio::test(flavor = "current_thread")]
async fn a_pool_with_no_tier_below_the_device_serves() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let model = crate::store::registry::register_model(16, &[8], &[2]);
    let planner = Arc::new(ResidencyPlanner::new(Arc::new(RegistryPool::new(
        model, 0, false,
    ))));
    let (pid, _) = process(&planner, model, &[]);
    assert!(planner.admit(pid).now_or_never().is_some(), "seated");
    let demand = super::Demand {
        kv_pages: 4,
        rs: Default::default(),
    };
    let acquired = planner
        .acquire(pid, pid, demand)
        .now_or_never()
        .expect("pages stand free")
        .expect("served");
    assert!(
        matches!(acquired, super::Acquired::Granted(_)),
        "granted on the device alone"
    );
}

/// A process whose declared context the device never holds alone (it
/// states no end of its own), asking a page that fits: the same ask meets
/// the same answer whatever else holds the pool. Idle, it is granted;
/// asked again with the pool held by others, it waits for room and is
/// granted once room comes back. Never refused for an end it may never reach (the
/// "435 kv pages … states no end" 500 a chat met only under load, the
/// same chat passing idle): what it asks past the device is refused by
/// the ask itself ([`PlannerError::PastPool`]), the same idle or loaded.
#[tokio::test(flavor = "current_thread")]
async fn an_ask_that_fits_meets_the_same_answer_idle_and_loaded_whatever_the_context() {
    use crate::store::{registry, shared};

    let _schedule = crate::policy::schedule::TEST_LOCK.write().await;
    let pool = shared::tests::pool();
    let list = pool.list().unwrap();
    let total = pool.room().list_slots;
    let shared = Arc::new(std::sync::Mutex::new(pool));
    let engines = [registry::EngineStores {
        shared: Some(shared.clone()),
        // Ten times the device's kv pages, in tokens.
        max_context: 10 * total as usize * 16,
        ..Default::default()
    }];
    let model = registry::register_model_with_chunks(16, &engines);
    let port = Arc::new(RegistryPool::new(model, 0, true));
    assert!(
        crate::store::registry::get(model, 0).context_pages > 9 * u64::from(total),
        "its context is past the device"
    );
    let planner = Arc::new(ResidencyPlanner::new(port));
    let page = Demand {
        kv_pages: 1,
        rs: RsUnits::default(),
    };
    let ask = |planner: &Arc<ResidencyPlanner>| {
        let pid = ProcessId::new_v4();
        planner.register(pid);
        planner.note_admitted(pid);
        (pid, planner.fire_in_flight(pid))
    };

    let (idle, _fire) = ask(&planner);
    let granted = planner.acquire(idle, idle, page).now_or_never();
    assert!(
        matches!(granted, Some(Ok(super::Acquired::Granted(_)))),
        "idle: granted: {:?}",
        granted.map(|r| r.err())
    );

    // Loaded: every free list slot held by others.
    let free =
        u64::from(shared.lock().unwrap().pool().free_chunks()) * u64::from(list.slots_per_chunk);
    let held = shared.lock().unwrap().take_refs(list.pool, free).unwrap();
    // The same process asks again, mid-stream, with the pool held by
    // others (a newcomer would be the admission's to refuse, and retried).
    let loaded = idle;
    let pages = planner.port.reserve_device_up_to(u32::MAX);
    assert_eq!(planner.port.device_stats().0, 0, "nothing free");
    let mut request = std::pin::pin!(planner.acquire(loaded, loaded, page));
    let first = request.as_mut().now_or_never();
    assert!(
        first.is_none(),
        "loaded: it waits for room, not refused: {:?}",
        first.map(|r| r.err())
    );
    planner.port.release_device(pages);
    shared.lock().unwrap().give_refs(list.pool, &held);
    planner.pages_freed();
    let mut answer = None;
    for _ in 0..50 {
        crate::rt::yield_now().await;
        if let Some(found) = request.as_mut().now_or_never() {
            answer = Some(found);
            break;
        }
    }
    assert!(
        matches!(answer, Some(Ok(super::Acquired::Granted(_)))),
        "loaded: granted once room comes back, as idle: {:?}",
        answer.map(|r| r.err())
    );

    // Past the device: the ask itself is refused, by name.
    let refused = planner
        .acquire(
            idle,
            idle,
            Demand {
                kv_pages: total + 1,
                rs: RsUnits::default(),
            },
        )
        .now_or_never();
    assert!(
        matches!(refused, Some(Err(PlannerError::PastPool { .. }))),
        "an ask past the device is refused by the ask: {:?}",
        refused.map(|r| r.err())
    );
    // The kind of that refusal is kept as handed to the process: its
    // result leads with the code, however the guest wraps the words, and
    // the gateway reads it as the client's to shorten (a 400).
    let error = planner.handed(idle).expect("handed");
    assert_eq!(error.code(), Some(super::NEVER_FITS), "{error}");
    let led = error.lead(format!("prefill submit: pipeline: KV capacity: {error}"));
    assert!(led.starts_with("[never_fits] prefill submit: "), "{led}");
}

struct Alone(#[allow(dead_code)] tokio::sync::RwLockWriteGuard<'static, ()>);

impl Drop for Alone {
    fn drop(&mut self) {
        crate::policy::schedule::install(None);
    }
}

fn seats(slots: u32) -> Arc<ResidencyPlanner> {
    Arc::new(ResidencyPlanner::new(Arc::new(GrowingPool {
        slots: AtomicU32::new(slots),
        sweeps: AtomicU32::new(0),
    })))
}

fn registered<const N: usize>(planner: &ResidencyPlanner) -> [ProcessId; N] {
    std::array::from_fn(|_| {
        let pid = ProcessId::new_v4();
        planner.register(pid);
        pid
    })
}

fn hold_all_but(free: &[ProcessId]) {
    use crate::policy::schedule::{Table, install};
    let rows = free.iter().map(|&pid| (pid, false)).collect();
    install(Some(Table::new(Default::default(), None, rows, Some(true))));
}

fn gates(limit: usize) -> (Arc<OrderedSemaphore>, Arc<OrderedSemaphore>) {
    let bind = OrderedSemaphore::new("bind", limit, true);
    let exec = OrderedSemaphore::after("execution", limit, true, vec![bind.clone()]);
    (bind, exec)
}

async fn start(
    planner: &ResidencyPlanner,
    bind: &Arc<OrderedSemaphore>,
    exec: &Arc<OrderedSemaphore>,
    pid: ProcessId,
    binding: Option<OrderedPermit>,
) -> Option<Seat> {
    take_seat(
        pid,
        Some(planner),
        binding,
        [Some(bind.clone()), Some(exec.clone())],
    )
    .await
}

#[tokio::test(flavor = "current_thread")]
async fn a_burst_past_the_state_seats_is_all_answered() {
    use std::sync::Mutex;

    let _schedule = Alone(crate::policy::schedule::TEST_LOCK.write().await);
    let planner = seats(3);
    let (bind, exec) = gates(3);
    let pids: [ProcessId; 24] = registered(&planner);
    let remaining = Arc::new(Mutex::new(pids.to_vec()));
    let mut tasks = tokio::task::JoinSet::new();
    for pid in pids.into_iter().rev() {
        let (planner, bind, exec) = (planner.clone(), bind.clone(), exec.clone());
        let remaining = remaining.clone();
        tasks.spawn(async move {
            planner.admit(pid).await;
            let permits = start(&planner, &bind, &exec, pid, None).await.unwrap();
            tokio::time::sleep(std::time::Duration::from_millis(1)).await;
            let mut remaining = remaining.lock().unwrap();
            remaining.retain(|p| *p != pid);
            hold_all_but(&remaining[..remaining.len().min(3)]);
            planner.reschedule();
            planner.unregister(pid);
            drop(permits);
            exec.regrant();
        });
    }
    crate::rt::time::timeout(std::time::Duration::from_secs(5), tasks.join_all())
        .await
        .expect("the burst should finish");
}

#[tokio::test(flavor = "current_thread")]
async fn the_prewarm_holder_joins_bind_before_releasing_its_permit() {
    let _schedule = Alone(crate::policy::schedule::TEST_LOCK.write().await);
    let [older, younger] = std::array::from_fn(|_| ProcessId::new_v4());
    crate::policy::schedule::apply(crate::policy::schedule::Change {
        keys: vec![(older, Some(1))],
        ..Default::default()
    });
    let prewarm = OrderedSemaphore::new("prewarm", 1, true);
    let bind = OrderedSemaphore::after("bind", 1, true, vec![prewarm.clone()]);
    let prior = prewarm.acquire_owned(older).await;
    let mut next = std::pin::pin!(bind.clone().acquire_owned(younger));
    assert!(next.as_mut().now_or_never().is_none());
    let first = bind.handoff(older, Some(prior)).now_or_never().unwrap();
    drop(first);
    assert!(next.as_mut().now_or_never().is_some());
}

#[tokio::test(flavor = "current_thread")]
async fn a_granted_execution_permit_cannot_start_a_newly_held_request() {
    let _schedule = Alone(crate::policy::schedule::TEST_LOCK.write().await);
    let planner = seats(1);
    let [held, free] = registered(&planner);
    let exec = OrderedSemaphore::new("execution", 1, true);
    let granted = exec.clone().acquire_owned(held).await;
    // Publish the hold before this planner reads the schedule change.
    hold_all_but(&[free]);
    assert!(!planner.start_state(held));
    drop(granted);
    assert_eq!(
        planner.check_state(free, |proc| {
            assert!(crate::policy::schedule::try_hold(free).is_none());
            proc.charged = true;
        }),
        Some(true)
    );
}

#[tokio::test(flavor = "current_thread")]
async fn cancellation_and_holds_release_permits_during_and_after_reseating() {
    use super::proc::Residency;

    let _schedule = Alone(crate::policy::schedule::TEST_LOCK.write().await);
    let planner = seats(1);
    let [running, first, second, chosen] = registered(&planner);
    let (bind, exec) = gates(1);
    bind.add_permits(1);
    let running_seat = start(&planner, &bind, &exec, running, None).await;
    planner.with_inner(|inner| {
        for pid in [first, second] {
            let proc = inner.procs.get_mut(&pid).unwrap();
            proc.charged = true;
            proc.state = Residency::Evicted;
        }
    });
    let mut one = std::pin::pin!(start(&planner, &bind, &exec, first, None));
    let mut two = std::pin::pin!(start(&planner, &bind, &exec, second, None));
    assert!(one.as_mut().now_or_never().is_none());
    assert!(two.as_mut().now_or_never().is_none());
    assert_eq!(bind.available_permits(), 0);

    hold_all_but(&[running, chosen]);
    planner.reschedule();
    planner.unregister(first);
    assert!(matches!(one.as_mut().now_or_never(), Some(None)));
    drop(running_seat);
    planner.unregister(running);
    assert!(two.as_mut().now_or_never().is_none());
    assert_eq!(bind.available_permits(), 2);
    let seat = start(&planner, &bind, &exec, chosen, None).await.unwrap();
    planner.with_inner(|inner| {
        let proc = inner.procs.get_mut(&chosen).unwrap();
        proc.state = Residency::Evicted;
        proc.parked = Some(one_slot());
    });
    planner.reseated(chosen, seat);
    assert_eq!(exec.available_permits(), 0);
    planner.unregister(chosen);
    assert_eq!(exec.available_permits(), 1);
}
