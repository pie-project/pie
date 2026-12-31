use super::*;

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

use tokio::sync::Notify;

use crate::store::rs::RsUnits;

use super::proc::{PendingBind, Proc, Residency};
use super::reclaim::Reclaim;
use super::wait::{EntryKey, WaitKind};

use crate::planner::grant::Demand;
use crate::store::kv::page_table::PhysicalKvPageId;
use std::sync::atomic::AtomicU32;

fn allocation(demand: Demand) -> WaitKind {
    WaitKind::Allocation {
        demand,
        notify: Arc::new(Notify::new()),
        outcome: None,
        yielded: false,
        rise: false,
        snapshot: false,
    }
}

struct RacePool {
    free: parking_lot::Mutex<Vec<PhysicalKvPageId>>,
    total: u32,
    stall: AtomicU32,
    host: u32,
    pulls: parking_lot::Mutex<Vec<u32>>,
    host_total: u32,
    // A registered model whose RS store backs the slot calls.
    rs_model: Option<usize>,
    /// A shared pool's segment walk the planner's grow asks, as
    /// `RegistryPool`'s does: the waiter registered short, then promised a
    /// grow only where the walk's next step maps a segment.
    grow: Option<crate::store::shared::SharedGrow>,
    /// The room signal the planner set (`PoolPort::set_room_signal`).
    signal: parking_lot::Mutex<Option<crate::store::slots::RoomSignal>>,
    /// The scheduler's fires held for room, each with its set's lease.
    held_fires: HeldFires,
    /// `PoolPort::others_chunks_most`, as a test sets it.
    others: parking_lot::Mutex<HashMap<ProcessId, u32>>,
    /// The device pages a process's own channels hold, which `total` is net
    /// of (`PoolPort::guest_fixed_pages_of`).
    channels: parking_lot::Mutex<HashMap<ProcessId, u64>>,
}

type HeldFires = Arc<parking_lot::Mutex<HashMap<ProcessId, Vec<Box<dyn std::any::Any + Send>>>>>;

impl RacePool {
    fn new(total: u32) -> Self {
        Self {
            free: parking_lot::Mutex::new(Vec::new()),
            total,
            stall: AtomicU32::new(0),
            host: 0,
            pulls: parking_lot::Mutex::new(Vec::new()),
            host_total: 0,
            rs_model: None,
            grow: None,
            signal: parking_lot::Mutex::new(None),
            held_fires: HeldFires::default(),
            others: parking_lot::Mutex::default(),
            channels: parking_lot::Mutex::default(),
        }
    }

    fn with_rs<R>(&self, f: impl FnOnce(&mut crate::store::rs::RsStore) -> R) -> Option<R> {
        let stores = crate::store::registry::get(self.rs_model?, 0);
        let mut rs = stores.rs.lock().unwrap();
        Some(f(&mut rs))
    }

    fn with_swap(total: u32, host: u32) -> Self {
        Self {
            host,
            host_total: host,
            ..Self::new(total)
        }
    }

    fn refill_after_stall(&self, n: u32, stall: u32) {
        self.stall.store(stall, Ordering::SeqCst);
        let mut free = self.free.lock();
        for i in 0..n {
            free.push(PhysicalKvPageId(i));
        }
    }
}

impl PoolPort for RacePool {
    fn others_chunks_most(&self, pid: ProcessId) -> u32 {
        self.others.lock().get(&pid).copied().unwrap_or(u32::MAX)
    }
    fn guest_fixed_pages_of(&self, pid: ProcessId) -> Option<u64> {
        self.channels.lock().get(&pid).copied()
    }
    fn give_back_held(
        &self,
        pid: ProcessId,
    ) -> std::pin::Pin<Box<dyn Future<Output = usize> + Send>> {
        let taken = self.held_fires.lock().remove(&pid);
        Box::pin(std::future::ready(taken.map_or(0, |fires| fires.len())))
    }
    fn set_room_signal(&self, signal: crate::store::slots::RoomSignal) {
        *self.signal.lock() = Some(signal);
    }
    fn grow(&self, need: Demand) -> bool {
        let Some(grow) = &self.grow else {
            return false;
        };
        let short = if need.kv_pages > 0 {
            crate::store::shared::tests::Short::Kv
        } else {
            crate::store::shared::tests::Short::State
        };
        crate::store::shared::tests::wait_short(&mut grow.shared().lock().unwrap(), short);
        grow.promise_grow()
    }
    fn chunk_stats(&self) -> ChunkStats {
        ChunkStats {
            pages: (self.free.lock().len() as u32, self.total),
            rs: self
                .with_rs(|rs| (rs.available(), rs.capacity()))
                .unwrap_or_default(),
        }
    }
    fn host_stats(&self) -> (u32, u32) {
        (self.host, self.host_total)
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
        self.host_total > 0
    }
    fn locus(&self) -> (usize, usize) {
        (self.rs_model.unwrap_or(0), 0)
    }
    fn reserve_device(&self, count: u32) -> Option<Vec<PhysicalKvPageId>> {
        let mut free = self.free.lock();
        if (free.len() as u32) < count {
            return None;
        }
        let at = free.len() - count as usize;
        Some(free.split_off(at))
    }
    fn reserve_device_up_to(&self, count: u32) -> Vec<PhysicalKvPageId> {
        self.pulls.lock().push(count);
        if self
            .stall
            .try_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1))
            .is_ok()
        {
            return Vec::new();
        }
        let mut free = self.free.lock();
        let take = (free.len() as u32).min(count) as usize;
        let at = free.len() - take;
        free.split_off(at)
    }
    fn release_device(&self, pages: Vec<PhysicalKvPageId>) {
        self.free.lock().extend(pages);
    }
    fn reserve_rs(&self, need: RsUnits) -> Option<crate::store::rs::RsGrant> {
        self.with_rs(|rs| rs.reserve(need))
            .unwrap_or_else(|| Some(Default::default()))
    }
    fn release_rs(&self, grant: crate::store::rs::RsGrant) {
        self.with_rs(|rs| rs.release_reservation(grant));
    }
    fn reclaim_sharing(&self, working_sets: &[crate::store::rs::RsWorkingSetId]) -> usize {
        self.with_rs(|rs| rs.reclaim_sharing(working_sets))
            .unwrap_or(0)
    }
    fn prepare_sweep(
        &self,
        _keep: &HashSet<crate::store::kv::page_table::WorkingSetId>,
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
        0
    }
    fn prepare_demote(&self, _room: usize) -> Option<crate::store::kv::KvResidencyTxn> {
        None
    }
}

#[test]
fn a_younger_process_is_not_admitted_while_an_older_one_is_preempted() {
    let _schedule = crate::policy::schedule::TEST_LOCK.blocking_read();
    use futures::FutureExt;
    let planner = Arc::new(ResidencyPlanner::new(
        Arc::new(RacePool::new(8)) as Arc<dyn PoolPort>
    ));
    let [evicted, killed, younger] = [(); 3].map(|_| ProcessId::new_v4());
    for pid in [evicted, killed, younger] {
        planner.register(pid);
    }
    planner.with_inner(|inner| inner.procs.get_mut(&evicted).unwrap().state = Residency::Evicted);
    let mut admit = std::pin::pin!(planner.admit(younger));
    assert!(admit.as_mut().now_or_never().is_none());

    planner.with_inner(|inner| {
        inner.procs.get_mut(&evicted).unwrap().state = Residency::Resident;
        inner.killing.insert(killed);
    });
    assert!(admit.as_mut().now_or_never().is_none());

    let respawn = ProcessId::new_v4();
    planner.register_with_seq(respawn, planner.spawn_seq(killed).unwrap());
    planner.unregister(killed);
    assert!(planner.admit(respawn).now_or_never().is_some());
    assert!(admit.as_mut().now_or_never().is_none());
    planner.note_admitted(respawn);
    assert!(admit.as_mut().now_or_never().is_some());
}

#[test]
fn a_head_short_of_state_beside_free_pages_is_funded_by_eviction() {
    let _schedule = crate::policy::schedule::TEST_LOCK.blocking_read();
    // The head lacks a state slot while the device has kv pages to
    // spare: the pages a queued decode step asks for are supply, not a
    // deficit the eviction planner should defer on.
    let model = crate::store::registry::register_model(16, &[64], &[2]);
    let stores = crate::store::registry::get(model, 0);
    {
        let mut rs = stores.rs.lock().unwrap();
        let ws = rs.create_working_set(crate::store::rs::RsGeometry {
            state_size: 64,
            buffer_page_tokens: 4,
        });
        let folded = rs.prepare_group(ws, true, false, None, None, None).unwrap();
        let published = rs.publish_prepared(folded).unwrap();
        rs.settle(published);
    }
    let pool = Arc::new(RacePool {
        rs_model: Some(model),
        ..RacePool::new(64)
    });
    pool.refill_after_stall(64, 0);
    let planner = Arc::new(ResidencyPlanner::new(pool.clone() as Arc<dyn PoolPort>));
    let (head, younger) = (ProcessId::new_v4(), ProcessId::new_v4());
    for pid in [head, younger] {
        planner.register(pid);
        planner.note_admitted(pid);
    }
    planner.with_inner(|inner| {
        for (pid, kv_pages, slots) in [(head, 0, 2), (younger, 1, 0)] {
            let rs = RsUnits {
                slots,
                pages: 0,
                ..RsUnits::default()
            };
            inner.enqueue(pid, allocation(Demand { kv_pages, rs }));
        }
    });
    let victims = planner.victim_set().expect("the head is short");
    assert_eq!(
        victims.deficit,
        Reclaim {
            pages: 0,
            rs: RsUnits {
                slots: 1,
                pages: 0,
                ..RsUnits::default()
            }
        }
    );
    assert_eq!(victims.members.len(), 1);
    assert_eq!(victims.members[0].pid, younger);
}

/// A pool of eight pages beside the four a prompt's own channels hold: an ask
/// of ten fits once its passes ahead have given those back, and waits for
/// them; one of thirteen fits no pool it could have, and is told so.
#[test]
fn an_ask_its_own_channels_stand_in_the_way_of_is_not_hopeless() {
    let _schedule = crate::policy::schedule::TEST_LOCK.blocking_read();
    for (kv_pages, channels, hopeless) in [(10, 4, false), (13, 4, true), (10, 0, true)] {
        let pool = Arc::new(RacePool::new(8));
        let planner = Arc::new(ResidencyPlanner::new(pool.clone() as Arc<dyn PoolPort>));
        let pid = ProcessId::new_v4();
        planner.register(pid);
        planner.note_admitted(pid);
        pool.channels.lock().insert(pid, channels);
        let ask = allocation(Demand {
            kv_pages,
            rs: RsUnits::default(),
        });
        let key = planner.with_inner(|inner| inner.enqueue(pid, ask));
        assert_eq!(
            planner.check_hog(key, pid),
            hopeless,
            "{kv_pages} beside {channels}"
        );
    }
}

/// A dry pool of eight pages, an older lane's growth and a younger prompt
/// waiting on it, neither holding a page a kill could free: the off run's
/// moment, when a third process had just finished.
fn dry_pool_two_asks(planner: &ResidencyPlanner) -> Vec<EntryKey> {
    planner.with_inner(|inner| {
        [(ProcessId::new_v4(), 1), (ProcessId::new_v4(), 3)]
            .into_iter()
            .map(|(pid, kv_pages)| {
                let seq = inner.next_seq;
                inner.next_seq += 1;
                let mut proc = Proc::new(seq);
                proc.admitted = true;
                inner.procs.insert(pid, proc);
                inner.enqueue(
                    pid,
                    allocation(Demand {
                        kv_pages,
                        rs: RsUnits::default(),
                    }),
                )
            })
            .collect()
    })
}

fn unfailed(planner: &ResidencyPlanner, keys: &[EntryKey]) -> usize {
    planner.with_inner(|inner| {
        keys.iter()
            .filter(|key| {
                matches!(
                    inner.queue[key].kind,
                    WaitKind::Allocation { outcome: None, .. }
                )
            })
            .count()
    })
}

type HeldResidency = Arc<std::sync::Mutex<crate::inferlet::process::residency::ProcessResidency>>;

/// A process about to leave: registered and admitted, its residency naming
/// one KV working set that holds two device pages. With `hold`, the set
/// holds the process's [`crate::planner::Departure`] as its context gives
/// it one.
struct Leaving {
    pid: ProcessId,
    ws: crate::store::kv::working_set::KvWorkingSet,
    departure: Arc<crate::planner::Departure>,
    residency: HeldResidency,
}

fn leaving(planner: &Arc<ResidencyPlanner>, model: usize, hold: bool) -> Leaving {
    use crate::inferlet::process::residency::{ProcessResidency, register_residency};
    let stores = crate::store::registry::get(model, 0);
    let id = crate::store::registry::with_kv_lock(&stores.kv, "test", |kv| {
        let id = kv.create_working_set();
        kv.reserve(id, 2).unwrap();
        let mut granted = kv.reserve_device_pages(2).unwrap();
        kv.ensure_backed_reserved(id, 2, &mut granted).unwrap();
        id
    });
    let ws = crate::store::kv::working_set::KvWorkingSet::new(model, 0, id, 16);
    let pid = ProcessId::new_v4();
    let residency = Arc::new(std::sync::Mutex::new(ProcessResidency::default()));
    residency
        .lock()
        .unwrap()
        .kv_working_sets
        .insert((model, 0, id), ws.suspend_handle());
    register_residency(pid, Arc::downgrade(&residency));
    planner.register(pid);
    planner.note_admitted(pid);
    let departure = planner.departure(pid).expect("a registered process");
    assert!(Arc::ptr_eq(&departure, &planner.departure(pid).unwrap()));
    if hold {
        ws.hold_departure(departure.clone());
    }
    Leaving {
        pid,
        ws,
        departure,
        residency,
    }
}

/// `Process::terminate`'s planner steps: the planner forgets it, it gives
/// its own hold up, its residency goes. Its working set, still in the
/// resource table the teardown holds, is what is left.
fn terminate(
    planner: &Arc<ResidencyPlanner>,
    leaving: Leaving,
) -> (ProcessId, crate::store::kv::working_set::KvWorkingSet) {
    planner.unregister(leaving.pid);
    drop(leaving.departure);
    crate::inferlet::process::residency::unregister_residency(leaving.pid);
    drop(leaving.residency);
    assert!(planner.departure(leaving.pid).is_none(), "it has left");
    (leaving.pid, leaving.ws)
}

/// A dry pool of eight pages at `model`'s locus, where the departing
/// processes' working sets live.
fn departure_pool(model: usize) -> Arc<dyn PoolPort> {
    Arc::new(RacePool {
        rs_model: Some(model),
        ..RacePool::new(8)
    })
}

fn on_its_way_back(planner: &ResidencyPlanner, pid: ProcessId) -> Option<u32> {
    planner.with_inner(|inner| inner.evicting.get(&pid).map(|mark| mark.pages))
}

fn plan_after_stall(planner: &Arc<ResidencyPlanner>) {
    crate::rt::test_clock::start();
    planner.with_inner(|inner| assert!(inner.unmet_head().is_some()));
    crate::rt::test_clock::advance(super::plan::STALL_LIMIT);
    for _ in 0..2 {
        planner.plan();
        planner.tick();
    }
    crate::rt::test_clock::stop();
}

#[test]
fn a_departure_held_behind_a_long_fire_is_waited_for_however_long() {
    // The departed process's working set is released while a fire still
    // leases it (a launch can take minutes): its pages come back only when
    // the lease drops. Past the stall limit, the empty asker still waits for
    // the release itself.
    let model = crate::store::registry::register_model(16, &[64], &[2]);
    crate::planner::init_planner(model, 0, ResidencyPlanner::new(departure_pool(model)));
    let planner = crate::planner::planner_for(model, 0).expect("the test model's planner");
    let keys = dry_pool_two_asks(&planner);
    let gone = leaving(&planner, model, true);
    let lease = gone.ws.fire_lease().expect("a fire leases the working set");
    let (pid, ws) = terminate(&planner, gone);
    ws.release();
    drop(ws);
    plan_after_stall(&planner);
    assert_eq!(
        unfailed(&planner, &keys),
        2,
        "an ask fails while the departure's release waits on a fire"
    );
    assert_eq!(on_its_way_back(&planner, pid), Some(2));
    drop(lease);
    assert_eq!(
        on_its_way_back(&planner, pid),
        None,
        "the fire's end releases the working set"
    );
    plan_after_stall(&planner);
    assert_eq!(
        unfailed(&planner, &keys),
        1,
        "a stall that outlasts the release is a wedge"
    );
}

#[test]
fn a_burst_serves_exactly_the_fundable_prefix_in_one_pass() {
    let _schedule = crate::policy::schedule::TEST_LOCK.blocking_read();
    let pool = Arc::new(RacePool::new(64));
    let planner = Arc::new(ResidencyPlanner::new(pool.clone() as Arc<dyn PoolPort>));

    let holder = ProcessId::new_v4();
    planner.register(holder);
    planner.note_admitted(holder);

    let demand = Demand {
        kv_pages: 1,
        rs: RsUnits::default(),
    };
    let pids: Vec<ProcessId> = (0..6)
        .map(|_| {
            let pid = ProcessId::new_v4();
            planner.register(pid);
            planner.note_admitted(pid);
            pid
        })
        .collect();
    let keys: Vec<EntryKey> = planner.with_inner(|inner| {
        pids.iter()
            .map(|&pid| inner.enqueue(pid, allocation(demand)))
            .collect()
    });

    planner.with_inner(|inner| {
        let waiter = inner.queue.get_mut(&keys[2]).expect("parked");
        let WaitKind::Allocation { yielded, .. } = &mut waiter.kind else {
            unreachable!()
        };
        *yielded = true;
    });

    pool.refill_after_stall(4, 0);
    pool.pulls.lock().clear();
    planner.plan();

    let served: Vec<bool> = planner.with_inner(|inner| {
        keys.iter()
            .map(
                |key| match &inner.queue.get(key).expect("still queued").kind {
                    WaitKind::Allocation { outcome, .. } => outcome.is_some(),
                    WaitKind::Restore { .. } | WaitKind::BindRoom { .. } => unreachable!(),
                },
            )
            .collect()
    });
    assert_eq!(
        served,
        vec![true, true, false, true, true, false],
        "exactly the fundable FCFS prefix is served, the yielded entry is \
         passed over rather than funded, and the ask past the supply waits"
    );
    assert_eq!(
        planner.diagnostics().serves_total,
        4,
        "one grant per served waiter"
    );
    let pulls = pool.pulls.lock().clone();
    assert_eq!(
        pulls,
        vec![1, 4, 1],
        "the head is covered by the ordinary absorb rung (1), the REST of \
         the run is asked for in a SINGLE pull (4 — the four live asks \
         behind the head), and the one ask the supply did not reach \
         re-enters the absorb rung (1). The pre-burst drain took one \
         absorb round trip per served waiter (vec![1, 1, 1, 1, 1]), which \
         is the serialization this removes"
    );
    assert_eq!(
        planner.diagnostics().device_pages_free,
        0,
        "the burst consumed what it pulled"
    );
    assert_eq!(
        planner.diagnostics().accumulation,
        0,
        "and stranded nothing in the accumulation"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn a_host_swap_full_victim_is_parked_until_host_room_returns() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let pool = Arc::new(RacePool::new(4));
    let planner = Arc::new(ResidencyPlanner::new(pool.clone()));

    let head = ProcessId::new_v4();
    let victim = ProcessId::new_v4();
    for pid in [head, victim] {
        planner.register(pid);
        planner.note_admitted(pid);
    }

    // A newcomer whose first ask does not fit now is refused at
    // admission; asked again as an admitted lane's growth, it waits.
    refused_at_admission_then_seated(&planner, head, 1);
    let p = planner.clone();
    let head_task = crate::rt::spawn(async move {
        p.acquire(
            head,
            head,
            Demand {
                kv_pages: 1,
                rs: RsUnits::default(),
            },
        )
        .await
    });
    for _ in 0..200 {
        crate::rt::yield_now().await;
        if planner.diagnostics().queue.len() == 1 {
            break;
        }
    }
    assert_eq!(planner.diagnostics().queue.len(), 1, "the head must park");

    let members = |planner: &Arc<ResidencyPlanner>| {
        planner
            .victim_set()
            .map(|set| set.members.iter().map(|v| v.pid).collect::<Vec<_>>())
            .unwrap_or_default()
    };
    assert_eq!(
        members(&planner),
        vec![victim],
        "the younger resident is the head's victim"
    );

    planner.eviction_failed_host_swap_full(victim);
    assert!(
        members(&planner).is_empty(),
        "a host-swap-blocked victim must not be re-picked"
    );
    assert_eq!(planner.diagnostics().host_swap_exhaustions_total, 1);

    planner.clear_host_swap_blocks();
    assert_eq!(
        members(&planner),
        vec![victim],
        "returned host room must re-arm the parked victim"
    );
    assert_eq!(planner.diagnostics().host_swap_unblocks_total, 1);

    head_task.abort();
}

/// An eviction moves its victim's recurrent state off the device, where
/// the engine's own count of how far a record is folded does not follow:
/// it waits for a fold the device counts to settle, as it waits for the
/// fires, and goes on when it has, whichever way the fire ended. One whose
/// folds the host counted waits for nothing.
#[tokio::test(flavor = "current_thread")]
async fn an_eviction_waits_for_a_fold_the_device_counts() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    use crate::inferlet::process::residency::{ProcessResidency, register_residency};
    use crate::store::rs::RsGeometry;
    use futures::FutureExt;

    for (device_counted, failure) in [
        (false, None),
        (true, None),
        (true, Some("pipeline: forward failed: device lost")),
    ] {
        // No host rows: an eviction that gets as far as asking the store
        // finds the host short and ends there, with no engine to copy.
        let model = crate::store::registry::register_model(16, &[4], &[2]);
        let stores = crate::store::registry::get(model, 0);
        let ws = {
            let mut rs = stores.rs.lock().unwrap();
            let ws = rs.create_working_set(RsGeometry {
                state_size: 64,
                buffer_page_tokens: 4,
            });
            let folded = rs.prepare_group(ws, true, false, None, None, None).unwrap();
            let published = rs.publish_prepared(folded).unwrap();
            rs.settle(published);
            rs.fold(ws, 4);
            if device_counted {
                rs.begin_device_fold(ws);
            }
            ws
        };
        let pid = ProcessId::new_v4();
        let residency = Arc::new(std::sync::Mutex::new(ProcessResidency::default()));
        residency
            .lock()
            .unwrap()
            .rs_working_sets
            .insert((model, 0, ws));
        register_residency(pid, Arc::downgrade(&residency));
        let pool = RacePool {
            rs_model: Some(model),
            ..RacePool::new(0)
        };
        let planner = Arc::new(ResidencyPlanner::new(Arc::new(pool)));
        planner.register(pid);
        planner.note_admitted(pid);

        let mut evicting = std::pin::pin!(super::exec::evict(planner.clone(), pid));
        let asked = evicting.as_mut().now_or_never().is_some();
        assert_eq!(
            asked, !device_counted,
            "only a fold the device counts keeps the suspend waiting"
        );
        if device_counted {
            stores
                .rs
                .lock()
                .unwrap()
                .end_device_fold(ws, failure.is_none().then_some(3), failure);
            assert!(
                evicting.as_mut().now_or_never().is_some(),
                "the fold's end is what it waited for"
            );
        }
        assert_eq!(
            stores.rs.lock().unwrap().frozen(ws),
            Ok(if device_counted && failure.is_none() {
                7
            } else {
                4
            })
        );
    }
}

fn park_asks(planner: &ResidencyPlanner, pid: ProcessId, asks: &[u32]) -> Vec<EntryKey> {
    planner.with_inner(|inner| {
        asks.iter()
            .map(|&kv_pages| {
                inner.enqueue(
                    pid,
                    allocation(Demand {
                        kv_pages,
                        rs: RsUnits::default(),
                    }),
                )
            })
            .collect()
    })
}

/// text-completion-bench, 96 MiB, a 5,000-token lane beside seven short
/// ones: once nothing of the process ran, its sixth short lane parked for a
/// state slot its own five held sets and scattered pages left no chunk for.
/// It held all the pool held, so the restart freed only its own and the
/// replay stalled in the same place, hundreds of times a minute. A stalled
/// victim that alone holds anything fails instead, saying so.
#[test]
fn a_stalled_process_that_alone_holds_the_pool_fails_instead_of_restarting() {
    let _schedule = crate::policy::schedule::TEST_LOCK.blocking_read();
    let model = crate::store::registry::register_model(16, &[64], &[2]);
    let planner = Arc::new(ResidencyPlanner::new(departure_pool(model)));
    let process = leaving(&planner, model, false);
    let pid = process.pid;
    crate::inferlet::process::declare_restartable(pid);
    let keys = park_asks(&planner, pid, &[4]);
    assert!(planner.sole_holder(pid));
    plan_after_stall(&planner);
    planner.with_inner(|inner| {
        let WaitKind::Allocation {
            outcome: Some(Err(error)),
            ..
        } = &inner.queue[&keys[0]].kind
        else {
            panic!("the parked ask fails");
        };
        assert!(
            matches!(
                error,
                PlannerError::Starved {
                    cause: StarveCause::CannotFreeRoom,
                    ..
                }
            ),
            "{error}"
        );
        assert!(
            error.to_string().contains("There wasn't enough memory"),
            "{error}"
        );
        assert_eq!(error.code(), Some(super::STARVED));
    });
    assert_eq!(
        planner.stats.starvation_restarts.load(Ordering::Relaxed),
        0,
        "no replay into the same wall"
    );
    drop(terminate(&planner, process));
}

/// An eviction whose copy to the host fails is never tried again: the
/// process is failed by name (a kill in flight, counted as an eviction
/// fault, not a rollback) and leaves the victims, so the next round moves
/// another. An eviction that found nothing to move faults nobody.
#[test]
fn an_eviction_whose_copy_fails_faults_its_process_and_the_next_is_moved() {
    let _schedule = crate::policy::schedule::TEST_LOCK.blocking_read();
    // A full pool: the head's page is a deficit only an eviction funds.
    let pool = Arc::new(RacePool::new(64));
    let planner = Arc::new(ResidencyPlanner::new(pool.clone() as Arc<dyn PoolPort>));
    let (head, first, second) = (
        ProcessId::new_v4(),
        ProcessId::new_v4(),
        ProcessId::new_v4(),
    );
    for pid in [head, first, second] {
        planner.register(pid);
        planner.note_admitted(pid);
    }
    planner.with_inner(|inner| {
        inner.enqueue(
            head,
            allocation(Demand {
                kv_pages: 1,
                rs: RsUnits::default(),
            }),
        );
    });
    let members = |planner: &Arc<ResidencyPlanner>| -> HashSet<ProcessId> {
        planner
            .victim_set()
            .expect("the head is short")
            .members
            .iter()
            .map(|victim| victim.pid)
            .collect()
    };
    assert_eq!(members(&planner), HashSet::from([first, second]));

    // Negative control: an eviction that found nothing to move keeps its
    // process out of this round but fails nobody.
    planner.eviction_found_nothing(second);
    assert_eq!(planner.stats.eviction_faults.load(Ordering::Relaxed), 0);
    assert!(!planner.with_inner(|inner| inner.killing.contains(&second)));
    planner.clear_host_swap_blocks();
    assert_eq!(members(&planner), HashSet::from([first, second]));

    // The copy fails: the process is failed once, by name, and never
    // picked again; the other is the round's victim.
    let rollbacks = planner.stats.eviction_rollbacks.load(Ordering::Relaxed);
    planner.eviction_copy_failed(
        first,
        "role-slots to HostPinned copy: a slot copy names shape 131072",
    );
    assert_eq!(planner.stats.eviction_faults.load(Ordering::Relaxed), 1);
    assert_eq!(
        planner.stats.eviction_rollbacks.load(Ordering::Relaxed),
        rollbacks,
        "a fault is no rollback"
    );
    assert!(planner.with_inner(|inner| inner.killing.contains(&first)));
    for _ in 0..3 {
        assert_eq!(
            members(&planner),
            HashSet::from([second]),
            "the failed process is not tried again"
        );
    }
    assert_eq!(planner.stats.eviction_faults.load(Ordering::Relaxed), 1);
}

/// A pool whose segment walk is `grow` over `pool`, the planner's grow
/// asking it; the device dry, a host to evict to, and a head short one page
/// with younger residents behind it. The head's entry key.
fn short_of_a_grow(
    pool: crate::store::shared::SharedPool,
    target: u32,
) -> (
    Arc<ResidencyPlanner>,
    crate::store::shared::SharedGrow,
    EntryKey,
) {
    use crate::governor::PoolTarget;
    let shared: crate::store::shared::Shared = Arc::new(std::sync::Mutex::new(pool));
    let planner_cell: Arc<std::sync::OnceLock<std::sync::Weak<ResidencyPlanner>>> = Arc::default();
    let told = planner_cell.clone();
    let mut grow = crate::store::shared::SharedGrow::new(0, 44, shared).with_no_grow(move || {
        if let Some(planner) = told.get().and_then(std::sync::Weak::upgrade) {
            planner.no_grow();
        }
    });
    let _ = grow.retarget(u64::from(target));
    let port = RacePool {
        grow: Some(grow.clone()),
        ..RacePool::with_swap(4, 64)
    };
    let planner = Arc::new(ResidencyPlanner::new(Arc::new(port)));
    planner_cell.set(Arc::downgrade(&planner)).unwrap();
    let key = planner.with_inner(|inner| {
        let mut keys = Vec::new();
        for _ in 0..3 {
            let pid = ProcessId::new_v4();
            let seq = inner.next_seq;
            inner.next_seq += 1;
            let mut proc = Proc::new(seq);
            proc.admitted = true;
            inner.procs.insert(pid, proc);
            keys.push(pid);
        }
        inner.enqueue(
            keys[0],
            allocation(Demand {
                kv_pages: 1,
                rs: RsUnits::default(),
            }),
        )
    });
    (planner, grow, key)
}

/// Whether the plan went on to `plan_eviction` for the head `key`: the
/// eviction rung deferred, a move started, or the head noted short for the
/// policy (nothing the planner may move covers it).
fn reached_eviction(planner: &ResidencyPlanner, key: EntryKey) -> bool {
    planner.stats.eviction_deferrals.load(Ordering::Relaxed) > 0
        || planner.stats.evictions_started.load(Ordering::Relaxed) > 0
        || planner.short.lock().is_short(key.1)
}

/// A grow the plan waits on that the walk does not make (the governor
/// lowered its target since the promise) wakes the planner with no grow,
/// and that plan goes on past the grow to eviction, on the event alone.
#[tokio::test(flavor = "current_thread")]
async fn a_grow_the_walk_does_not_make_wakes_the_plan_into_eviction() {
    use crate::governor::PoolTarget;
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let pool = crate::store::shared::tests::grow_pool(false, false);
    let mapped = pool.mapped_segments();
    let (planner, mut grow, key) = short_of_a_grow(pool, u32::MAX);
    planner.plan();
    assert_eq!(planner.stats.grow_waits.load(Ordering::Relaxed), 1);
    assert_eq!(
        planner.diagnostics().grow_parked,
        1,
        "the head parks behind the grow"
    );
    assert!(grow.grow_promised());
    assert!(!reached_eviction(&planner, key), "waiting on the grow");
    let _ = grow.retarget(u64::from(mapped));
    grow.walk().await;
    let d = planner.diagnostics();
    assert_eq!(d.no_grows_total, 1, "the walk told no grow");
    assert_eq!(
        d.grow_waits_total, 1,
        "and the plan it woke did not wait again"
    );
    assert_eq!(d.grow_parked, 0);
    assert!(reached_eviction(&planner, key), "it went on to eviction");
}

/// A shared pool's chunks for a bind short of room: free, held by idle
/// cache (dropped by `reclaim_idle`), or held by a resident's guest state.
/// Chunk ids stand for kv pages one a chunk.
struct BindRoomPool {
    free: parking_lot::Mutex<Vec<u32>>,
    cache: parking_lot::Mutex<Vec<u32>>,
    total: u32,
    host: u32,
    /// The registered model whose kv store its victims' pages lie in.
    model: usize,
    /// The process whose state holds the chunks, if one does
    /// ([`PoolPort::chunk_occupants`]): each chunk of the pool, whole.
    occupant: parking_lot::Mutex<Option<ProcessId>>,
    /// The pool's count of room given back (`room_gives`).
    gives: std::sync::atomic::AtomicU64,
    /// The free chunks a restore's own parked guest state retakes first
    /// ([`PoolPort::room_beside_own`]).
    own: parking_lot::Mutex<Vec<u32>>,
    /// Parked state lying on the device: each chunk it holds whole, and
    /// the process it parked with ([`PoolPort::parked_occupants`]).
    parked: parking_lot::Mutex<Vec<(u32, ProcessId)>>,
    /// Host slots held (of `host`), and disk slots free.
    host_used: AtomicU32,
    disk_free: AtomicU32,
    /// The moves of parked state down a tier, in order: `"spill"` (host kv
    /// on down to disk) or `"park"` (role slots to the host).
    moved: parking_lot::Mutex<Vec<&'static str>>,
    /// Scattered free ids a compaction would join into the runs asked
    /// ([`PoolPort::compaction_comes`]), and how often it was asked.
    compactable: std::sync::atomic::AtomicBool,
    compactions: AtomicU32,
    /// Chunks residents' kv pages hold, one resident's whole: a shape the
    /// head's runs are not, emptied (free for any shape) once their
    /// resident moves off the device.
    kv: parking_lot::Mutex<Vec<(u32, ProcessId)>>,
    /// Its free chunks are handed out as device pages (a chunk a page), as
    /// an activation rise's grant takes them; else it hands out none.
    pages: std::sync::atomic::AtomicBool,
    /// Moves of parked state down a tier that begin and then fail (the
    /// engine refused the copy), counted down.
    park_down_fails: AtomicU32,
    /// Disk slots only idle cache holds (`PoolPort::idle_below_device`):
    /// room a suspend makes by dropping it.
    disk_idle: AtomicU32,
    /// The state budget's headroom: the chunks that may be opened, free
    /// ones beyond it standing open but unusable (`None`: no budget).
    headroom: parking_lot::Mutex<Option<u32>>,
    /// The pages a unit of state (an rs slot) stands for (`rs_as_pages`).
    rs_pages: AtomicU32,
    /// The state slots free (`rs_stats`).
    rs_free: AtomicU32,
    /// The store's placement refuses a restore its map stands
    /// (`PoolPort::restore_stands`).
    store_refuses: std::sync::atomic::AtomicBool,
    /// Chunks several processes' slots share (a forked prompt's prefix
    /// pages, a shared guest item): each chunk, the slots it holds, and
    /// each holder's share ([`PoolPort::chunk_occupants`]).
    shared: parking_lot::Mutex<Vec<super::pool::ChunkHeld>>,
    /// Whether a move down of parked state takes the shared slots every
    /// holder of which it moves (the store's sweep of evicted processes'
    /// kv left on the device), or leaves them on the device.
    sweeps_shared: std::sync::atomic::AtomicBool,
    /// Where set, what a reclaim frees waits on a fire's retirement
    /// here (`returning`), as the kv store's pages read by a fire in
    /// flight do: a reclaim frees only what is short past them.
    retiring: parking_lot::Mutex<Option<Vec<u32>>>,
    /// The cache chunks reclaims let go, in all.
    reclaimed: AtomicU32,
}

impl BindRoomPool {
    fn new(total: u32, cache: std::ops::Range<u32>, host: u32) -> Self {
        Self {
            free: parking_lot::Mutex::new(Vec::new()),
            cache: parking_lot::Mutex::new(cache.collect()),
            total,
            host,
            model: 0,
            occupant: parking_lot::Mutex::new(None),
            gives: std::sync::atomic::AtomicU64::new(0),
            own: parking_lot::Mutex::new(Vec::new()),
            parked: parking_lot::Mutex::new(Vec::new()),
            host_used: AtomicU32::new(0),
            disk_free: AtomicU32::new(0),
            moved: parking_lot::Mutex::new(Vec::new()),
            compactable: std::sync::atomic::AtomicBool::new(false),
            compactions: AtomicU32::new(0),
            kv: parking_lot::Mutex::new(Vec::new()),
            pages: std::sync::atomic::AtomicBool::new(false),
            park_down_fails: AtomicU32::new(0),
            disk_idle: AtomicU32::new(0),
            headroom: parking_lot::Mutex::new(None),
            rs_pages: AtomicU32::new(0),
            rs_free: AtomicU32::new(0),
            store_refuses: std::sync::atomic::AtomicBool::new(false),
            shared: parking_lot::Mutex::new(Vec::new()),
            sweeps_shared: std::sync::atomic::AtomicBool::new(true),
            retiring: parking_lot::Mutex::new(None),
            reclaimed: AtomicU32::new(0),
        }
    }

    /// The fire reading what reclaims let go retires: it comes free, and
    /// the planner hears of it as a settle tells it.
    fn retire(&self, planner: &Arc<ResidencyPlanner>) {
        let back = self
            .retiring
            .lock()
            .as_mut()
            .map(std::mem::take)
            .unwrap_or_default();
        self.free.lock().extend(back);
        planner.pages_freed();
    }

    /// The kv chunks of residents no longer on the device go back free,
    /// each a room given back: their moves landed.
    fn land_moves(&self, planner: &ResidencyPlanner) -> u32 {
        let gone: Vec<u32> = self
            .kv
            .lock()
            .iter()
            .filter(|&&(_, pid)| {
                // Here a move finds no working set to copy (none is
                // registered): one tried (blocked as found nothing) lands
                // as one that copied would.
                planner.with_inner(|inner| {
                    inner.prepare_blocked.contains(&pid)
                        || inner
                            .procs
                            .get(&pid)
                            .is_none_or(|proc| proc.state != Residency::Resident)
                })
            })
            .map(|&(chunk, _)| chunk)
            .collect();
        self.kv.lock().retain(|(chunk, _)| !gone.contains(chunk));
        self.free.lock().extend(&gone);
        self.gives.fetch_add(gone.len() as u64, Ordering::Relaxed);
        gone.len() as u32
    }

    /// Whether `pieces` disjoint runs of `run` adjacent free ids stand.
    fn runs_free(&self, run: u32, pieces: u32) -> bool {
        let mut ids = self.free.lock().clone();
        ids.sort_unstable();
        let (mut runs, mut stretch) = (0u32, 0u32);
        for (at, &id) in ids.iter().enumerate() {
            stretch = if at > 0 && ids[at - 1] + 1 == id {
                stretch + 1
            } else {
                1
            };
            if stretch == run {
                runs += 1;
                stretch = 0;
            }
        }
        // As the pool's own count: no more runs than the budget opens.
        if let Some(headroom) = *self.headroom.lock() {
            runs = runs.min(headroom / run.max(1));
        }
        runs >= pieces
    }
}

impl PoolPort for BindRoomPool {
    fn prepare_demote_now(&self) -> Option<crate::store::kv::KvResidencyTxn> {
        None
    }
    fn drop_disallowed(&self) -> usize {
        0
    }
    /// Its own retake (`own`, single chunks) takes its chunks first; what
    /// is short is the rest of `need` (the head's need as the planner reads
    /// it, its own retake's single chunks among them), laid in what that
    /// leaves.
    fn restore_placement(
        &self,
        pid: ProcessId,
        need: &super::pool::RunNeed,
        state: RsUnits,
        _kv_pages: u32,
        bind: &[(u32, u32)],
    ) -> super::pool::RestorePlacement {
        let _ = (pid, state, bind);
        let refuses = self.store_refuses.load(Ordering::Relaxed);
        let free = self.free.lock().clone();
        let opened: Vec<u32> = self
            .own
            .lock()
            .iter()
            .copied()
            .filter(|c| free.contains(c))
            .collect();
        let own = opened.len() as u32;
        let rest = super::pool::RunNeed::of(need.entries().iter().map(|&(run, pieces)| {
            (
                run,
                if run == 1 {
                    pieces.saturating_sub(own)
                } else {
                    pieces
                },
            )
        }));
        let beside = super::pool::ChunkMap {
            free: free
                .iter()
                .copied()
                .filter(|c| !opened.contains(c))
                .collect(),
            headroom: self.headroom.lock().map(|room| room.saturating_sub(own)),
            ..super::pool::ChunkMap::default()
        };
        let stands = !refuses
            && beside
                .cheapest_need(&rest)
                .is_some_and(|moves| moves.is_empty());
        super::pool::RestorePlacement {
            opened,
            room: None,
            short: if stands {
                super::pool::RunNeed::default()
            } else {
                rest
            },
            bind_free_runs: None,
        }
    }
    fn chunk_stats(&self) -> ChunkStats {
        let rs = self.rs_free.load(Ordering::Relaxed);
        ChunkStats {
            pages: (self.free.lock().len() as u32, self.total),
            rs: (
                RsUnits {
                    slots: rs,
                    ..RsUnits::default()
                },
                RsUnits {
                    slots: rs.max(8),
                    ..RsUnits::default()
                },
            ),
        }
    }
    fn host_stats(&self) -> (u32, u32) {
        (
            self.host - self.host_used.load(Ordering::Relaxed),
            self.host,
        )
    }
    fn disk_stats(&self) -> (u32, u32) {
        let free = self.disk_free.load(Ordering::Relaxed);
        (free, free + self.disk_idle.load(Ordering::Relaxed))
    }
    fn rs_host_stats(&self) -> (RsUnits, RsUnits) {
        Default::default()
    }
    fn parked_occupants(&self, except: ProcessId) -> super::pool::ChunkMap {
        super::pool::ChunkMap {
            held: self
                .parked
                .lock()
                .iter()
                .filter(|&&(_, pid)| pid != except)
                .map(|&(chunk, pid)| super::pool::ChunkHeld {
                    chunk,
                    used: 1,
                    by: vec![(pid, 1)],
                })
                .chain(self.shared.lock().iter().filter_map(|held| {
                    let by: Vec<_> = held
                        .by
                        .iter()
                        .copied()
                        .filter(|&(pid, _)| pid != except)
                        .collect();
                    (!by.is_empty()).then(|| super::pool::ChunkHeld { by, ..held.clone() })
                }))
                .collect(),
            free: self.free.lock().clone(),
            ..Default::default()
        }
    }
    /// One host slot a chunk of parked state: the host full, host kv goes
    /// to disk for it first, a slot a chunk; with no host tier, the parked
    /// state goes to disk itself.
    fn move_parked_down(
        &self,
        planner: &Arc<ResidencyPlanner>,
        pids: &[ProcessId],
        _order: &[ProcessId],
    ) -> bool {
        // Shared slots every holder of which moves down go with them, as
        // the store's sweep takes evicted processes' kv left on the device.
        if self.sweeps_shared.load(Ordering::Relaxed) {
            let swept: Vec<u32> = self
                .shared
                .lock()
                .iter()
                .filter(|held| held.by.iter().all(|(pid, _)| pids.contains(pid)))
                .map(|held| held.chunk)
                .collect();
            if !swept.is_empty() {
                self.shared
                    .lock()
                    .retain(|held| !swept.contains(&held.chunk));
                self.free.lock().extend(&swept);
                self.gives.fetch_add(swept.len() as u64, Ordering::Relaxed);
                self.moved.lock().push("sweep");
                let planner = planner.clone();
                crate::rt::spawn(async move { planner.parked_down_done(true) });
                return true;
            }
        }
        let chunks: Vec<u32> = self
            .parked
            .lock()
            .iter()
            .filter(|(_, pid)| pids.contains(pid))
            .map(|&(chunk, _)| chunk)
            .collect();
        // An evicted process's state left on the device (kept with the
        // residents' here, `kv`): it goes down to disk at once.
        let state: Vec<u32> = self
            .kv
            .lock()
            .iter()
            .filter(|(_, pid)| pids.contains(pid))
            .map(|&(chunk, _)| chunk)
            .collect();
        if !state.is_empty() && chunks.is_empty() {
            self.kv.lock().retain(|(_, pid)| !pids.contains(pid));
            self.free.lock().extend(state);
            self.moved.lock().push("state");
            let planner = planner.clone();
            crate::rt::spawn(async move { planner.parked_down_done(true) });
            return true;
        }
        if chunks.is_empty() {
            return false;
        }
        if self
            .park_down_fails
            .try_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1))
            .is_ok()
        {
            let planner = planner.clone();
            crate::rt::spawn(async move { planner.parked_down_done(false) });
            return true;
        }
        let want = chunks.len() as u32;
        let host_free = self.host - self.host_used.load(Ordering::Relaxed);
        if self.host == 0 && self.disk_free.load(Ordering::Relaxed) >= want {
            // No host tier (unified memory): to disk at once.
            self.disk_free.fetch_sub(want, Ordering::Relaxed);
            self.parked.lock().retain(|(_, pid)| !pids.contains(pid));
            self.free.lock().extend(chunks);
            self.moved.lock().push("disk");
        } else if self.host > 0 && host_free >= want {
            self.host_used.fetch_add(want, Ordering::Relaxed);
            self.parked.lock().retain(|(_, pid)| !pids.contains(pid));
            self.free.lock().extend(chunks);
            self.moved.lock().push("park");
        } else if self.disk_free.load(Ordering::Relaxed) >= want {
            self.disk_free.fetch_sub(want, Ordering::Relaxed);
            self.host_used.fetch_sub(want, Ordering::Relaxed);
            self.moved.lock().push("spill");
        } else {
            return false;
        }
        let planner = planner.clone();
        crate::rt::spawn(async move { planner.parked_down_done(true) });
        true
    }
    fn reclaim_idle(&self, short: super::pool::IdleShort) -> super::pool::IdleReclaim {
        if let Some(returning) = self.retiring.lock().as_mut() {
            let want = (short.kv_pages as usize).saturating_sub(returning.len());
            let mut cache = self.cache.lock();
            let take = want.min(cache.len());
            let dropped: Vec<u32> = cache.drain(..take).collect();
            self.reclaimed
                .fetch_add(dropped.len() as u32, Ordering::Relaxed);
            let freed = dropped.len() as u32;
            returning.extend(dropped);
            return super::pool::IdleReclaim {
                freed,
                returning: returning.len() as u32,
            };
        }
        let dropped: Vec<u32> = std::mem::take(&mut *self.cache.lock());
        let count = dropped.len() as u32;
        self.reclaimed.fetch_add(count, Ordering::Relaxed);
        self.free.lock().extend(dropped);
        super::pool::IdleReclaim {
            freed: count,
            returning: 0,
        }
    }
    fn reclaimable_idle(&self) -> u32 {
        self.cache.lock().len() as u32
    }
    fn idle_below_device(&self) -> (u32, u32) {
        (0, self.disk_idle.load(Ordering::Relaxed))
    }
    fn suspend_capable(&self) -> bool {
        self.host > 0
            || self.disk_free.load(Ordering::Relaxed) > 0
            || self.disk_idle.load(Ordering::Relaxed) > 0
    }
    fn locus(&self) -> (usize, usize) {
        (self.model, 0)
    }
    fn guest_room_free(&self, run: u32, pieces: u32) -> bool {
        self.runs_free(run, pieces)
    }
    fn guest_free_runs(&self, run: u32) -> u32 {
        (0..).take_while(|&k| self.runs_free(run, k + 1)).count() as u32
    }
    /// A rung here is the free chunks its raise takes, anywhere.
    fn rise_room(&self, _pid: ProcessId, rung: u32) -> super::pool::RiseRoom {
        if rung > self.total {
            return super::pool::RiseRoom::Past {
                need: rung,
                own: 0,
                total: self.total,
            };
        }
        if self.free.lock().len() as u32 >= rung {
            super::pool::RiseRoom::Fits
        } else {
            super::pool::RiseRoom::Short { pieces: rung }
        }
    }
    fn compaction_comes(&self, run: u32, pieces: u32) -> bool {
        let comes = !self.runs_free(run, pieces) && self.compactable.load(Ordering::Acquire);
        if comes {
            self.compactions.fetch_add(1, Ordering::Relaxed);
        }
        comes
    }
    fn rs_as_pages(&self, rs: RsUnits) -> u32 {
        rs.slots * self.rs_pages.load(Ordering::Relaxed)
    }
    fn chunks_as_pages(&self, chunks: u32) -> u32 {
        chunks
    }
    /// The chunks its own restore retakes first, single chunks.
    fn unpark_need(&self, _pid: ProcessId) -> super::pool::RunNeed {
        super::pool::RunNeed::one(1, self.own.lock().len() as u32)
    }
    fn state_chunks(&self) -> u32 {
        self.total
    }
    fn state_chunks_most(&self) -> u32 {
        self.total
    }
    fn room_gives(&self) -> u64 {
        self.gives.load(Ordering::Relaxed)
    }
    /// A resident's kv chunks and parked state lying on the device are
    /// room it holds, as the registry would count them for a real one.
    fn holds_device_room(&self, pid: ProcessId) -> bool {
        self.kv.lock().iter().any(|&(_, holder)| holder == pid)
            || self.parked.lock().iter().any(|&(_, holder)| holder == pid)
            || *self.occupant.lock() == Some(pid)
            || self
                .shared
                .lock()
                .iter()
                .any(|held| held.by.iter().any(|&(holder, _)| holder == pid))
    }
    fn room_beside_own(&self, _pid: ProcessId, run: u32, pieces: u32) -> bool {
        let own = self.own.lock().clone();
        let kept: Vec<u32> = self
            .free
            .lock()
            .iter()
            .copied()
            .filter(|c| !own.contains(c))
            .collect();
        let saved = std::mem::replace(&mut *self.free.lock(), kept);
        let fits = self.runs_free(run, pieces);
        *self.free.lock() = saved;
        fits
    }
    fn chunk_occupants(&self, pids: &[ProcessId]) -> super::pool::ChunkMap {
        let kv: Vec<super::pool::ChunkHeld> = self
            .kv
            .lock()
            .iter()
            .filter(|(_, pid)| pids.contains(pid))
            .map(|&(chunk, pid)| super::pool::ChunkHeld {
                chunk,
                used: 1,
                by: vec![(pid, 1)],
            })
            .chain(self.shared.lock().iter().filter_map(|held| {
                let by: Vec<_> = held
                    .by
                    .iter()
                    .copied()
                    .filter(|(pid, _)| pids.contains(pid))
                    .collect();
                (!by.is_empty()).then(|| super::pool::ChunkHeld { by, ..held.clone() })
            }))
            .collect();
        if !kv.is_empty() {
            return super::pool::ChunkMap {
                held: kv,
                free: self.free.lock().clone(),
                headroom: *self.headroom.lock(),
                ..Default::default()
            };
        }
        let Some(occupant) = *self.occupant.lock() else {
            return super::pool::ChunkMap::default();
        };
        if !pids.contains(&occupant) {
            return super::pool::ChunkMap::default();
        }
        super::pool::ChunkMap {
            held: (0..self.total)
                .map(|chunk| super::pool::ChunkHeld {
                    chunk,
                    used: 1,
                    by: vec![(occupant, 1)],
                })
                .collect(),
            free: Vec::new(),
            headroom: None,
            segment_chunks: 0,
        }
    }
    fn reserve_device(&self, count: u32) -> Option<Vec<PhysicalKvPageId>> {
        if !self.pages.load(Ordering::Acquire) {
            return None;
        }
        let mut free = self.free.lock();
        if (free.len() as u32) < count {
            return None;
        }
        let at = free.len() - count as usize;
        Some(
            free.split_off(at)
                .into_iter()
                .map(PhysicalKvPageId)
                .collect(),
        )
    }
    fn reserve_device_up_to(&self, count: u32) -> Vec<PhysicalKvPageId> {
        if !self.pages.load(Ordering::Acquire) {
            return Vec::new();
        }
        let mut free = self.free.lock();
        let take = (free.len() as u32).min(count) as usize;
        let at = free.len() - take;
        free.split_off(at)
            .into_iter()
            .map(PhysicalKvPageId)
            .collect()
    }
    fn release_device(&self, pages: Vec<PhysicalKvPageId>) {
        if self.pages.load(Ordering::Acquire) {
            self.free
                .lock()
                .extend(pages.into_iter().map(|page| page.0));
            self.gives.fetch_add(1, Ordering::Relaxed);
        }
    }
    fn reserve_rs(&self, _need: RsUnits) -> Option<crate::store::rs::RsGrant> {
        Some(Default::default())
    }
    fn release_rs(&self, _grant: crate::store::rs::RsGrant) {}
    fn reclaim_sharing(&self, _working_sets: &[crate::store::rs::RsWorkingSetId]) -> usize {
        0
    }
    fn prepare_sweep(
        &self,
        _keep: &HashSet<crate::store::kv::page_table::WorkingSetId>,
        _room: usize,
        _order: &[(crate::store::kv::page_table::WorkingSetId, u64)],
        _wanted: usize,
    ) -> Option<crate::store::kv::KvResidencyTxn> {
        None
    }
    fn prepare_demote(&self, _room: usize) -> Option<crate::store::kv::KvResidencyTxn> {
        None
    }
}

/// Idle cache fills the pool and what a reclaim lets go waits on a fire's
/// retirement: the bind short of a run of 3 has 3 chunks reclaimed, and
/// the next pass for the same shortfall counts them as returning, reclaims
/// nothing more and waits, never on a clock. Their retirement wakes it,
/// and it is served in them; the rest of the cache stays.
#[tokio::test(flavor = "current_thread")]
async fn a_bind_waits_for_what_its_reclaim_freed_to_retire_and_reclaims_no_more() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let pool = Arc::new(BindRoomPool::new(8, 0..8, 0));
    *pool.retiring.lock() = Some(Vec::new());
    let planner = Arc::new(ResidencyPlanner::new(pool.clone() as Arc<dyn PoolPort>));
    let pid = ProcessId::new_v4();
    planner.register(pid);
    planner.note_admitted(pid);
    let p = planner.clone();
    let mut waited = crate::rt::spawn(async move { p.wait_bind_room(pid, 3, 1, 0).await });
    for _ in 0..3 {
        planner.plan();
        for _ in 0..16 {
            tokio::task::yield_now().await;
        }
    }
    let early = tokio::time::timeout(std::time::Duration::from_millis(300), &mut waited).await;
    assert!(early.is_err(), "it waits for the retirement");
    assert_eq!(
        pool.reclaimed.load(Ordering::Relaxed),
        3,
        "the shortfall, once"
    );
    assert_eq!(pool.cache.lock().len(), 5, "no more of the cache went");
    assert_eq!(
        planner.stats.evictions_started.load(Ordering::Relaxed),
        0,
        "and no one moved for it"
    );
    pool.retire(&planner);
    waited.await.expect("the wait ends").expect("served");
    assert_eq!(pool.reclaimed.load(Ordering::Relaxed), 3);
    assert_eq!(pool.cache.lock().len(), 5);
}

/// Only a need that could never fit alone is refused, by name and at once:
/// a first frame past the whole pool, a bind whose runs are past it, and a
/// restore whose kv and runs together are past it. A need of the whole
/// pool is no refusal.
#[tokio::test(flavor = "current_thread")]
async fn a_need_past_the_whole_pool_is_refused_by_name_at_once() {
    use futures::FutureExt;
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let pool = Arc::new(RacePool::new(16));
    let planner = Arc::new(ResidencyPlanner::new(pool.clone() as Arc<dyn PoolPort>));
    let pid = ProcessId::new_v4();
    planner.register(pid);
    planner.note_admitted(pid);
    let demand = |kv_pages| Demand {
        kv_pages,
        rs: RsUnits::default(),
    };
    let refused = planner
        .acquire(pid, pid, demand(17))
        .now_or_never()
        .expect("refused at once, no wait");
    assert!(
        matches!(
            refused,
            Err(PlannerError::Impossible {
                need: 17,
                total: 16
            })
        ),
        "{:?}",
        refused.err()
    );
    pool.free.lock().extend((0..16).map(PhysicalKvPageId));
    assert!(
        matches!(
            planner.acquire(pid, pid, demand(16)).now_or_never(),
            Some(Ok(Acquired::Granted(_)))
        ),
        "the whole pool fits alone: it is served"
    );

    let pool = Arc::new(BindRoomPool::new(8, 0..0, 64));
    let planner = Arc::new(ResidencyPlanner::new(pool.clone() as Arc<dyn PoolPort>));
    planner.register(pid);
    planner.note_admitted(pid);
    let refused = planner
        .wait_bind_room(pid, 3, 3, 0)
        .now_or_never()
        .expect("refused at once, no wait");
    match refused {
        Err(
            error @ PlannerError::PastDevice {
                need: 9,
                total: 8,
                runs: Some((3, 3)),
                ..
            },
        ) => {
            assert!(
                error.to_string().contains("3 runs of 3 adjacent chunks"),
                "{error}"
            );
        }
        other => panic!("refused by name: {other:?}"),
    }
    assert!(
        planner
            .wait_bind_room(pid, 4, 2, 0)
            .now_or_never()
            .is_none(),
        "two runs of four fit eight chunks: it waits"
    );
    let other = ProcessId::new_v4();
    planner.register(other);
    planner.note_admitted(other);
    planner.with_inner(|inner| {
        let proc = inner.procs.get_mut(&other).unwrap();
        proc.state = Residency::Evicted;
        proc.roles_short = Some(super::proc::PendingBind {
            singles: 0,
            run: 3,
            pieces: 2,
            pages: 6,
        });
        inner.enqueue(other, WaitKind::Restore { demand: demand(3) });
    });
    let refused = planner
        .wait_resident(other)
        .now_or_never()
        .expect("refused at once, no wait");
    assert!(
        matches!(
            refused,
            Err(PlannerError::PastDevice {
                need: 9,
                total: 8,
                ..
            })
        ),
        "its kv beside its runs is past the pool: {refused:?}"
    );
}

/// A bind refused though the chunks free count for it, in pieces no move
/// joins, waits for as many more as the refusal says they lack: by its runs
/// alone its room stood, and nobody was moved for it.
#[test]
fn a_bind_waits_for_what_the_free_chunks_lack_in_pieces() {
    let short = |free, lacks| {
        let short = crate::store::roles::RolesError::EngineShort {
            runs: vec![(11, 3)],
            singles: 3,
            free,
            lacks,
        };
        crate::store::roles::RolesError::BindShort(Box::new(short)).room_runs()
    };
    assert_eq!(short(20, 16), Some((11, 3, 3)), "short by count");
    assert_eq!(short(43, 11), Some((11, 3, 21)), "54 chunks in all");
}

/// A bind whose room can never fit the device is refused by its code, and
/// the code goes with the text the bind's failure becomes: a driver reads
/// it there (`[never_fits] `, the request's own to shrink), as it reads a
/// shortage's (`[starved] `, a wait another try may land).
#[tokio::test(flavor = "current_thread")]
async fn a_bind_that_can_never_fit_fails_led_by_its_code() {
    use futures::FutureExt;
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let pool = Arc::new(BindRoomPool::new(8, 0..0, 64));
    let planner = Arc::new(ResidencyPlanner::new(pool.clone() as Arc<dyn PoolPort>));
    let pid = ProcessId::new_v4();
    planner.register(pid);
    planner.note_admitted(pid);
    let short = || {
        anyhow::Error::new(crate::store::roles::RolesError::BindShort(Box::new(
            crate::store::roles::RolesError::EngineShort {
                runs: vec![(3, 3)],
                singles: 0,
                free: 2,
                lacks: 7,
            },
        )))
    };
    let failed = crate::store::roles::bind_when_resident::<(), String, _, _, _, _, _, _>(
        pid,
        || async { Err(short()) },
        || async { Ok(()) },
        |_, _| async { Err("every segment is committed".to_string()) },
        || None,
        |_, _, _| false,
        |_, _, _| async { Ok(BindRoomWait::IdleOut) },
        |_, _, _| false,
        |run, pieces, singles| {
            let planner = planner.clone();
            async move {
                planner
                    .wait_bind_room(pid, run, pieces, singles)
                    .await
                    .map_err(|error| error.coded())
            }
        },
        || {},
        |_| {},
        || async {},
    )
    .now_or_never()
    .expect("refused at once, no wait")
    .expect_err("nine pages of eight");
    let said = format!("{failed:#}");
    assert!(
        said.contains("its wait for room ended: [never_fits] device memory can never hold"),
        "{said}"
    );
    // A guest is told it from its code on, however its bind is worded.
    let worded = |said: &str| crate::planner::told(format!("pipeline: register+bind: {said}"));
    let past = "[never_fits] device memory can never hold";
    assert!(worded(&said).starts_with(past), "{}", worded(&said));
    assert_eq!(
        worded("no such port"),
        "pipeline: register+bind: no such port"
    );
    // A step past what the device gives one is no wait either: the engine's
    // refusal of the served bind, whatever it is said under, at the first try.
    let tries = std::cell::Cell::new(0);
    let never = crate::store::roles::bind_when_resident::<(), String, _, _, _, _, _, _>(
        pid,
        || {
            tries.set(tries.get() + 1);
            let past = ::engine::Error::step_past(2 << 30, 1 << 30);
            async { Err(anyhow::Error::new(past).context("register+bind")) }
        },
        || async { Ok(()) },
        |_, _| async { Err("every segment is committed".to_string()) },
        || None,
        |_, _, _| false,
        |_, _, _| async { Ok(BindRoomWait::IdleOut) },
        |_, _, _| false,
        |_, _, _| async { Ok(BindRoomWait::Served) },
        || {},
        |_| {},
        || async {},
    )
    .now_or_never()
    .expect("refused at once, no wait")
    .expect_err("2 GiB in a piece of 1");
    let said = format!("{never:#}");
    assert!(
        said.starts_with("[never_fits] ") && said.contains("2147483648 bytes"),
        "{said}"
    );
    assert_eq!(worded(&said), said);
    assert_eq!(tries.get(), 1);
    let starved = PlannerError::Starved {
        need: 3,
        free: 0,
        total: 8,
        cause: StarveCause::CannotFreeRoom,
        state: None,
    };
    assert!(
        starved.coded().starts_with("[starved] "),
        "{}",
        starved.coded()
    );
}

/// A process suspended for its bind's room is restored only once that room
/// stands (the map shows its run beside its own), not on room for its kv
/// alone; while no run of its need stands it stays parked, no one moved and no
/// restore sent, however often the plan runs; the run appears and it is
/// restored, once.
#[tokio::test(flavor = "current_thread")]
async fn a_process_suspended_for_its_bind_s_room_is_restored_only_once_the_room_stands() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    // Its own stores: its restore runs against them, whatever another test
    // registered.
    let model = crate::store::registry::register_model(16, &[8], &[4]);
    let pool = Arc::new(BindRoomPool {
        model,
        ..BindRoomPool::new(8, 0..0, 64)
    });
    // Four chunks free, no three adjacent.
    pool.free.lock().extend([0, 2, 4, 6]);
    let planner = Arc::new(ResidencyPlanner::new(pool.clone() as Arc<dyn PoolPort>));
    let pid = ProcessId::new_v4();
    planner.register(pid);
    planner.note_admitted(pid);
    planner.with_inner(|inner| {
        let proc = inner.procs.get_mut(&pid).unwrap();
        proc.state = Residency::Evicted;
        proc.bind_room = Some(super::proc::PendingBind {
            singles: 0,
            run: 3,
            pieces: 1,
            pages: 3,
        });
        inner.enqueue(
            pid,
            WaitKind::Restore {
                demand: Demand::default(),
            },
        );
    });
    for _ in 0..50 {
        planner.pages_freed();
        planner.poke();
        for _ in 0..10 {
            crate::rt::yield_now().await;
        }
    }
    assert_eq!(
        planner.stats.restores.load(Ordering::Relaxed),
        0,
        "no run of its need: not restored"
    );
    assert_eq!(
        planner.stats.evictions_started.load(Ordering::Relaxed),
        0,
        "no one moved, no cycle"
    );
    // The run appears.
    pool.free.lock().push(1);
    pool.gives.fetch_add(1, Ordering::Relaxed);
    planner.pages_freed();
    for _ in 0..200 {
        crate::rt::yield_now().await;
        if planner.stats.restores.load(Ordering::Relaxed) > 0 {
            break;
        }
    }
    assert_eq!(
        planner.stats.restores.load(Ordering::Relaxed),
        1,
        "its room stands: restored once"
    );
}

/// `pid`, a newcomer, asks `pages` with no room for them now (not on the
/// device, nor there by evictions landing below): refused at admission by
/// name, at once (the user's ruling: the client retries). Its retry stands
/// for an admitted lane's growth (seated), which is contention: it waits.
fn refused_at_admission_then_seated(planner: &Arc<ResidencyPlanner>, pid: ProcessId, pages: u32) {
    use futures::FutureExt;
    let refused = planner
        .acquire(
            pid,
            pid,
            Demand {
                kv_pages: pages,
                rs: RsUnits::default(),
            },
        )
        .now_or_never()
        .expect("refused at once, no wait");
    match refused {
        Err(error @ PlannerError::AdmissionRefused { .. }) => {
            assert_eq!(error.code(), Some(super::ADMISSION_REFUSED));
        }
        Err(other) => panic!("refused at admission, not {other}"),
        Ok(_) => panic!("a newcomer with no room now is refused at admission"),
    }
    planner.with_inner(|inner| inner.procs.get_mut(&pid).expect("registered").seated = true);
}

/// A head parked for two pages behind a holder's grant of the whole pool;
/// `drain` arms the planner's drain task (as `init_planner` does) or
/// leaves it unarmed (each parked waiter plans for itself).
async fn head_behind_a_held_grant(
    drain: bool,
) -> (
    Arc<ResidencyPlanner>,
    AllocationGrant,
    crate::rt::JoinHandle<Result<super::acquire::Acquired, PlannerError>>,
) {
    let pool = Arc::new(RacePool::new(4));
    pool.refill_after_stall(4, 0);
    let planner = Arc::new(ResidencyPlanner::new(pool.clone()));
    if drain {
        planner.arm_drain_task();
    }
    let (holder, head) = (ProcessId::new_v4(), ProcessId::new_v4());
    for pid in [holder, head] {
        planner.register(pid);
        planner.note_admitted(pid);
    }
    let grant = planner
        .grant_now(
            holder,
            Demand {
                kv_pages: 4,
                rs: RsUnits::default(),
            },
        )
        .expect("the pool is free: the holder's grant is taken at once");
    // A newcomer whose first ask does not fit now is refused at
    // admission; asked again as an admitted lane's growth, it waits.
    refused_at_admission_then_seated(&planner, head, 2);
    let p = planner.clone();
    let head_task = crate::rt::spawn(async move {
        p.acquire(
            head,
            head,
            Demand {
                kv_pages: 2,
                rs: RsUnits::default(),
            },
        )
        .await
    });
    for _ in 0..200 {
        crate::rt::yield_now().await;
        if planner.diagnostics().queue.len() == 1 {
            break;
        }
    }
    assert_eq!(planner.diagnostics().queue.len(), 1, "the head parks");
    // Quiet: the head stays parked with nothing else happening.
    for _ in 0..50 {
        crate::rt::yield_now().await;
    }
    assert!(
        !head_task.is_finished(),
        "nothing frees room: the head waits"
    );
    (planner, grant, head_task)
}

/// Whether `head_task` ends granted within a few scheduler turns: well
/// inside one planner step, never by the short-wait re-report
/// (`pressure::AGAIN`), the only other wake a quiet pool gives it.
async fn served_at_once(
    head_task: crate::rt::JoinHandle<Result<super::acquire::Acquired, PlannerError>>,
    since: std::time::Instant,
) {
    for _ in 0..50 {
        if head_task.is_finished() {
            break;
        }
        crate::rt::yield_now().await;
    }
    assert!(
        head_task.is_finished(),
        "room a dropped grant gave back serves the head within one step"
    );
    assert!(
        since.elapsed() < crate::policy::pressure::AGAIN,
        "served before any re-report"
    );
    match head_task.await.expect("the head's task ends") {
        Ok(super::acquire::Acquired::Granted(grant)) => assert_eq!(grant.remaining_kv(), 2),
        Ok(_) => panic!("the head yielded or requoted instead of being served"),
        Err(error) => panic!("the head was refused: {error}"),
    }
}

/// The drop may run under the planner's lock (a waiter's entry, its served
/// grant in it, removed under the lock): it takes no planner lock and plans
/// nothing itself, so it never deadlocks, and the head its room serves is
/// still served once the lock is let go.
#[tokio::test(flavor = "current_thread")]
async fn a_grant_dropped_under_the_planner_lock_does_not_deadlock() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    for drain in [true, false] {
        let (planner, grant, head_task) = head_behind_a_held_grant(drain).await;
        let p = planner.clone();
        let (done, dropped) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let guard = p.lock_inner();
            drop(grant);
            drop(guard);
            // And inside the planner's own critical section, a grant
            // holding pages (two of the four now free; the head asks two).
            let grant = p
                .try_reserve(Demand {
                    kv_pages: 2,
                    rs: RsUnits::default(),
                })
                .expect("four pages stand free");
            p.with_inner(|_| drop(grant));
            let _ = done.send(());
        });
        dropped
            .recv_timeout(Duration::from_secs(10))
            .expect("a grant dropped under the planner's lock must not deadlock");
        served_at_once(head_task, std::time::Instant::now()).await;
    }
}

/// A disk tier with no slot free but idle cache in it is room for a
/// suspend (it drops the cache to make its room, `make_swap_room`): the
/// head short of a run its occupant holds is funded, the occupant moved.
/// Counted as full, the planner returned with nothing issued (no swap room)
/// while the head fit the pool alone.
#[tokio::test(flavor = "current_thread")]
async fn a_disk_tier_full_of_idle_cache_is_room_for_a_victim() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let pool = Arc::new(BindRoomPool::new(8, 0..0, 0));
    pool.free.lock().extend([0, 2, 4, 6]);
    pool.disk_idle.store(64, Ordering::Relaxed);
    let planner = Arc::new(ResidencyPlanner::new(pool.clone() as Arc<dyn PoolPort>));
    let (binder, resident) = (ProcessId::new_v4(), ProcessId::new_v4());
    for pid in [binder, resident] {
        planner.register(pid);
        planner.note_admitted(pid);
    }
    *pool.occupant.lock() = Some(resident);
    let p = planner.clone();
    let bind = crate::rt::spawn(async move { p.wait_bind_room(binder, 2, 1, 0).await });
    for _ in 0..200 {
        crate::rt::yield_now().await;
        if planner.stats.evictions_started.load(Ordering::Relaxed) > 0 {
            break;
        }
    }
    assert!(
        planner.stats.evictions_started.load(Ordering::Relaxed) > 0,
        "the occupant is moved, the disk's idle cache its room"
    );
    bind.abort();
}

/// A swap tier nearly full (a tight disk budget) defers the eviction rung only
/// while something in flight can bring the head its pages. With no fire, move
/// or kill under way, and residents neither firing nor parked in the queue
/// (blocked elsewhere: on another process, a sibling lane), the rung goes on:
/// a fleet read as not stalled by its waiters' kinds would defer the head for
/// good.
#[tokio::test(flavor = "current_thread")]
async fn a_nearly_full_swap_defers_eviction_only_while_something_is_in_flight() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let pool = Arc::new(RacePool {
        host: 4,
        host_total: 64,
        ..RacePool::new(4)
    });
    let planner = Arc::new(ResidencyPlanner::new(pool.clone()));
    let head = ProcessId::new_v4();
    planner.register(head);
    planner.note_admitted(head);
    // Admitted, not idle, not queued, not firing: blocked outside the planner.
    for _ in 0..3 {
        let pid = ProcessId::new_v4();
        planner.register(pid);
        planner.note_admitted(pid);
    }
    let demand = Demand {
        kv_pages: 1,
        rs: RsUnits::default(),
    };
    let p = planner.clone();
    let parked = crate::rt::spawn(async move { p.acquire(head, head, demand).await });
    for _ in 0..200 {
        crate::rt::yield_now().await;
        if planner.diagnostics().queue.len() == 1 {
            break;
        }
    }
    assert_eq!(planner.diagnostics().queue.len(), 1, "the ask parks");
    assert!(!planner.is_wedged(), "its waiters' kinds read no stall");
    assert!(
        planner.with_inner(|inner| inner.nothing_in_flight()),
        "nothing is in flight"
    );
    planner.plan();
    assert_eq!(
        planner.stats.eviction_deferrals.load(Ordering::Relaxed),
        0,
        "nothing in flight brings supply: the rung goes on"
    );
    parked.abort();
}

/// Where no eviction can form the head's runs (scattered free chunks, their
/// gaps held by what no candidate moves) and nothing is in flight, moving
/// chunks is the only way: a compaction is asked and the head waits on it.
/// Out of every head's path, such a head waited for good with the pool able
/// to stand its runs.
#[tokio::test(flavor = "current_thread")]
async fn a_head_no_eviction_can_fund_asks_a_compaction() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let pool = Arc::new(BindRoomPool::new(8, 0..0, 64));
    pool.free.lock().extend([0, 2, 4, 6]);
    pool.compactable.store(true, Ordering::Release);
    let planner = Arc::new(ResidencyPlanner::new(pool.clone() as Arc<dyn PoolPort>));
    let binder = ProcessId::new_v4();
    planner.register(binder);
    planner.note_admitted(binder);
    // The gaps are held by no candidate (no occupant the planner may move).
    let p = planner.clone();
    let bind = crate::rt::spawn(async move { p.wait_bind_room(binder, 2, 1, 0).await });
    for _ in 0..200 {
        crate::rt::yield_now().await;
        if pool.compactions.load(Ordering::Relaxed) > 0 {
            break;
        }
    }
    assert!(
        pool.compactions.load(Ordering::Relaxed) > 0,
        "a compaction is asked"
    );
    assert!(
        planner.stats.compaction_waits.load(Ordering::Relaxed) > 0,
        "and waited on"
    );
    assert_eq!(
        planner.stats.evictions_started.load(Ordering::Relaxed),
        0,
        "no one to evict"
    );
    bind.abort();
}

/// The anti-thrash rule. A victim evicted for head H is not restored while H
/// waits unserved: its restore, ranked ahead of H, is passed over and H is the
/// head the planner funds. Once H is served the victim's restore goes;
/// restored for a waiting head, it is no eviction candidate for the next head
/// until it has fired once, and is one again after.
#[test]
fn a_victim_is_not_restored_before_its_head_nor_evicted_again_before_it_fires() {
    let planner = Arc::new(ResidencyPlanner::new(Arc::new(RacePool::with_swap(8, 64))));
    let (victim, head, next) = (
        ProcessId::new_v4(),
        ProcessId::new_v4(),
        ProcessId::new_v4(),
    );
    // The victim older than the head: its restore ranks ahead of the
    // head's ask, as in the loop.
    for pid in [victim, head, next] {
        planner.register(pid);
        planner.note_admitted(pid);
    }
    let demand = Demand {
        kv_pages: 2,
        rs: RsUnits::default(),
    };
    let head_key = planner.with_inner(|inner| {
        let head_key = inner.enqueue(head, allocation(demand));
        // Evicted for the head (as `commit_evictions` records it), its
        // restore queued at once.
        let proc = inner.procs.get_mut(&victim).unwrap();
        proc.state = Residency::Evicted;
        proc.evicted_for = Some(head);
        let restore_key = inner.enqueue(
            victim,
            WaitKind::Restore {
                demand: Demand::default(),
            },
        );
        assert!(
            restore_key < head_key,
            "the victim's restore ranks ahead of the head"
        );
        head_key
    });
    let unmet = |planner: &ResidencyPlanner| {
        planner.with_inner(|inner| inner.unmet_head().map(|(_, waiter)| waiter.pid))
    };
    assert_eq!(
        unmet(&planner),
        Some(head),
        "the head is funded, its victim's restore passed over"
    );

    // The head is served: its victim's restore goes.
    planner.with_inner(|inner| {
        inner.queue.remove(&head_key);
    });
    assert_eq!(
        unmet(&planner),
        Some(victim),
        "served, the head no longer holds it"
    );

    // Restored for a waiting head: no candidate for the next head until it
    // fires once.
    planner.with_inner(|inner| {
        inner.queue.retain(|_, waiter| waiter.pid != victim);
        inner.procs.get_mut(&victim).unwrap().state = Residency::Restoring;
    });
    planner.report_restored(victim);
    planner.with_inner(|inner| {
        inner.enqueue(next, allocation(demand));
        let proc = inner.procs.get_mut(&victim).unwrap();
        proc.idle = true;
        proc.progressed = true;
    });
    let members = |planner: &ResidencyPlanner| {
        planner
            .victim_set()
            .map(|set| set.members.iter().map(|v| v.pid).collect::<Vec<_>>())
            .unwrap_or_default()
    };
    // Something in flight (another's fire on its way): the victim can run.
    let running = planner.fire_in_flight(head);
    assert!(
        !members(&planner).contains(&victim),
        "restored for a waiting head and able to run: not moved back before it runs"
    );
    // Queued for its first fire's room while something is in flight: the ask
    // is part of that fire, so the mark still holds it (else it goes back down
    // before it runs).
    let own = planner.with_inner(|inner| inner.enqueue(victim, allocation(demand)));
    assert!(
        planner.with_inner(|inner| inner.unfired_protects(victim)),
        "queued for its first fire's room beside a fire in flight: still held"
    );
    planner.with_inner(|inner| {
        inner.queue.remove(&own);
    });
    // Nothing in flight anywhere: it still fires as soon as its lanes
    // wake, so the mark still holds it (moved back first, it went round
    // with the head it made room for: seed 4139); a head no move serves
    // meanwhile is passed over, no stall.
    drop(running);
    assert!(
        !members(&planner).contains(&victim),
        "nothing in flight: still able to run, not moved back before it runs"
    );
    // Waiting itself with nothing in flight (its lanes blocked on the
    // planner): it runs nothing, so the mark does not hold it, and no stall
    // comes of it.
    let own = planner.with_inner(|inner| inner.enqueue(victim, allocation(demand)));
    assert!(
        planner.with_inner(|inner| !inner.unfired_protects(victim)),
        "blocked on the head's progress with nothing in flight: the mark does not hold it"
    );
    planner.with_inner(|inner| {
        inner.queue.remove(&own);
    });
    // Able to run again, then fired once: a candidate for good.
    let running = planner.fire_in_flight(head);
    assert!(!members(&planner).contains(&victim));
    drop(planner.fire_in_flight(victim));
    assert!(
        members(&planner).contains(&victim),
        "fired once: a candidate again"
    );
    drop(running);
}

/// A head's own process is never among its victims, though waiting at its bind
/// it yields as its victims do: evicted first, it would be evicted again on
/// its return.
#[tokio::test(flavor = "current_thread")]
async fn a_bind_never_picks_its_own_process() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let pool = Arc::new(BindRoomPool::new(8, 0..0, 64));
    pool.free.lock().extend([0, 2, 4, 6]);
    let planner = Arc::new(ResidencyPlanner::new(pool.clone() as Arc<dyn PoolPort>));
    let binder = ProcessId::new_v4();
    planner.register(binder);
    planner.note_admitted(binder);
    planner.with_inner(|inner| inner.procs.get_mut(&binder).unwrap().bind_waiting = true);
    // Its own state holds the chunks between the free ones.
    *pool.occupant.lock() = Some(binder);
    let p = planner.clone();
    let bind = crate::rt::spawn(async move { p.wait_bind_room(binder, 2, 1, 0).await });
    for _ in 0..200 {
        crate::rt::yield_now().await;
    }
    assert_eq!(
        planner.stats.evictions_started.load(Ordering::Relaxed),
        0,
        "itself no victim"
    );
    assert!(
        planner.with_inner(|inner| inner.procs[&binder].state == Residency::Resident),
        "its process stays"
    );
    bind.abort();
}

/// A restore's step gathers its kv pages, then lays its runs, both from the
/// same free chunks. Its need is both: here one run of two and two kv pages,
/// one run and one more chunk standing. Asked the run alone, it stood, no one
/// moved, and gathering the pages broke it; asked both, the resident holding a
/// chunk beside them is moved.
#[tokio::test(flavor = "current_thread")]
async fn a_restore_is_funded_for_its_runs_and_its_kv_pages_together() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let pool = Arc::new(BindRoomPool::new(8, 0..0, 64));
    pool.free.lock().extend([0, 1, 4]);
    let planner = Arc::new(ResidencyPlanner::new(pool.clone() as Arc<dyn PoolPort>));
    let (head, resident) = (ProcessId::new_v4(), ProcessId::new_v4());
    for pid in [head, resident] {
        planner.register(pid);
        planner.note_admitted(pid);
    }
    pool.kv.lock().extend([
        (2, resident),
        (3, resident),
        (5, resident),
        (6, resident),
        (7, resident),
    ]);
    let key = planner.with_inner(|inner| {
        inner.procs.get_mut(&resident).unwrap().idle = true;
        let proc = inner.procs.get_mut(&head).unwrap();
        proc.state = Residency::Evicted;
        proc.roles_short = Some(super::proc::PendingBind {
            singles: 0,
            run: 2,
            pieces: 1,
            pages: 2,
        });
        inner.enqueue(
            head,
            WaitKind::Restore {
                demand: Demand {
                    kv_pages: 2,
                    rs: RsUnits::default(),
                },
            },
        )
    });
    // Its run, and its two pages' chunks beside it as single chunks (not
    // a run of their own): four chunks against three free.
    let mut need = super::pool::RunNeed::one(2, 1);
    need.add(1, 2);
    assert_eq!(
        planner.head_room(key),
        Some(need),
        "its run and its pages' chunks"
    );
    assert!(pool.guest_room_free(2, 1), "the run alone stands");
    planner.poke();
    for _ in 0..200 {
        crate::rt::yield_now().await;
        if planner.stats.evictions_started.load(Ordering::Relaxed) > 0 {
            break;
        }
    }
    assert!(
        planner.stats.evictions_started.load(Ordering::Relaxed) > 0,
        "the resident is moved for the run and the pages together"
    );
}

/// Passes are edge-triggered: a stuck state is said once and costs no pass
/// until an event moves the generation; its wakes are counted, and the next
/// event plans again.
#[tokio::test(flavor = "current_thread")]
async fn a_stuck_state_is_said_once_and_costs_no_pass_until_an_event() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let pool = Arc::new(BindRoomPool::new(8, 0..0, 0));
    pool.free.lock().extend([0, 2, 4, 6]);
    let planner = Arc::new(ResidencyPlanner::new(pool.clone() as Arc<dyn PoolPort>));
    let head = ProcessId::new_v4();
    planner.register(head);
    planner.note_admitted(head);
    planner.with_inner(|inner| {
        inner.enqueue(
            head,
            WaitKind::BindRoom {
                run: 2,
                pieces: 1,
                singles: 0,
                pages: 2,
                notify: Arc::new(Notify::new()),
                served: false,
                withdrawn: false,
                rise: None,
                idle: None,
            },
        );
    });
    // Scattered free chunks, no one to move: stuck.
    planner.plan();
    planner.plan();
    let passes = planner.stats.plan_passes.load(Ordering::Relaxed);
    let dumps = planner.stats.stall_dumps.load(Ordering::Relaxed);
    let maps = planner.stats.map_passes.load(Ordering::Relaxed);
    for _ in 0..100 {
        planner.plan();
    }
    assert_eq!(
        planner.stats.plan_passes.load(Ordering::Relaxed),
        passes,
        "no pass on no event"
    );
    assert_eq!(
        planner.stats.stall_dumps.load(Ordering::Relaxed),
        dumps,
        "said once"
    );
    assert_eq!(
        planner.stats.map_passes.load(Ordering::Relaxed),
        maps,
        "no map built"
    );
    assert!(
        planner.stats.skipped_wakes.load(Ordering::Relaxed) >= 100,
        "the wakes counted"
    );
    // An event: room given back. The next wake plans, and serves.
    pool.free.lock().push(1);
    pool.gives.fetch_add(1, Ordering::Relaxed);
    planner.plan();
    assert_eq!(
        planner.stats.plan_passes.load(Ordering::Relaxed),
        passes + 1,
        "planned on the event"
    );
}

/// A restore refused in an earlier unpark and short of its state slots now:
/// its step is the state slots (read ahead of its runs), while its refusal's
/// want is more free chunks than stood, which state given back inside open
/// chunks never moves. Any room given back wakes it, as for one never refused;
/// its wait says what it lacked.
#[tokio::test(flavor = "current_thread")]
async fn a_refused_restore_short_of_state_is_served_by_the_room_signal() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let model = crate::store::registry::register_model(16, &[8], &[4]);
    let pool = Arc::new(BindRoomPool {
        model,
        ..BindRoomPool::new(8, 0..0, 64)
    });
    let planner = Arc::new(ResidencyPlanner::new(pool.clone() as Arc<dyn PoolPort>));
    planner.arm_drain_task();
    let head = ProcessId::new_v4();
    planner.register(head);
    planner.note_admitted(head);
    let key = planner.with_inner(|inner| {
        let proc = inner.procs.get_mut(&head).unwrap();
        proc.state = Residency::Evicted;
        proc.roles_short = Some(PendingBind {
            singles: 0,
            run: 1,
            pieces: 1,
            pages: 1,
        });
        inner.enqueue(
            head,
            WaitKind::Restore {
                demand: Demand {
                    kv_pages: 0,
                    rs: RsUnits {
                        slots: 1,
                        ..RsUnits::default()
                    },
                },
            },
        )
    });
    planner.poke();
    for _ in 0..50 {
        crate::rt::yield_now().await;
    }
    let state = |planner: &ResidencyPlanner| planner.with_inner(|inner| inner.procs[&head].state);
    assert_eq!(state(&planner), Residency::Evicted, "no state slot free");
    assert_eq!(
        planner.with_inner(|inner| inner.queue.get(&key).map(|waiter| waiter.lacked)),
        Some("state slots, refused in its unpark before"),
        "its lack is recorded for its long wait"
    );
    let passes = planner.stats.plan_passes.load(Ordering::Relaxed);
    pool.rs_free.store(1, Ordering::Relaxed);
    planner.returns.slots_freed(crate::store::slots::RoomCount {
        tier: crate::store::slots::RoomTier::Device,
        chunks: 0,
        slots: 0,
    });
    for _ in 0..50 {
        crate::rt::yield_now().await;
    }
    assert!(
        planner.stats.plan_passes.load(Ordering::Relaxed) > passes,
        "the room signal plans it, no fire landing"
    );
}

/// A policy's hold (the test-pause policy holds a process for a while, then
/// lifts it): a process held and parked stays parked while room stands free
/// and its own lanes wait to be resident, and, taking sets that are off the
/// device, owes them parked; its restore is queued once the policy lifts it,
/// never before.
#[tokio::test(flavor = "current_thread")]
async fn a_process_held_below_the_floor_stays_parked_until_the_policy_lifts_it() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let planner = Arc::new(ResidencyPlanner::new(Arc::new(RacePool::new(64))));
    let pid = ProcessId::new_v4();
    planner.register(pid);
    planner.note_admitted(pid);
    let demand = Demand {
        kv_pages: 2,
        rs: RsUnits::default(),
    };
    planner.with_inner(|inner| {
        inner.reschedule(None, |_| (0, true));
        let proc = inner.procs.get_mut(&pid).unwrap();
        proc.state = Residency::Evicted;
        proc.parked = Some(demand);
    });
    let restore_queued = |planner: &ResidencyPlanner| {
        planner.with_inner(|inner| {
            inner
                .queue
                .values()
                .any(|waiter| waiter.pid == pid && matches!(waiter.kind, WaitKind::Restore { .. }))
        })
    };
    // Its lanes wait to be resident, 64 pages free.
    let p = planner.clone();
    let waiting = crate::rt::spawn(async move { p.wait_resident(pid).await });
    for _ in 0..50 {
        crate::rt::yield_now().await;
    }
    assert!(
        !restore_queued(&planner),
        "held: no restore queued for its waiting lanes"
    );
    assert_eq!(
        planner.with_inner(|inner| inner.procs[&pid].state),
        Residency::Evicted
    );
    // It takes sets off the device: owed, still parked.
    planner.owe(
        pid,
        Demand {
            kv_pages: 1,
            rs: RsUnits::default(),
        },
    );
    assert!(!restore_queued(&planner), "held: what it owes stays parked");
    assert_eq!(
        planner.with_inner(|inner| inner.procs[&pid].parked.map(|d| d.kv_pages)),
        Some(3),
        "parked with what it owes"
    );
    // The policy lifts it: its restore goes.
    planner.with_inner(|inner| inner.reschedule(None, |_| (1, false)));
    assert!(restore_queued(&planner), "lifted: its restore is queued");
    waiting.abort();
}

/// ENOSPC on an eviction's write (the disk tier's slot file full): nothing
/// on the device changed. The eviction is taken back, the process kept
/// resident and said by name, and it is no victim until the pool moves;
/// once it has, it is a candidate again.
#[test]
fn an_eviction_to_a_full_tier_is_taken_back_and_its_process_kept() {
    let planner = Arc::new(ResidencyPlanner::new(Arc::new(RacePool::with_swap(8, 64))));
    let pid = ProcessId::new_v4();
    planner.register(pid);
    planner.note_admitted(pid);
    planner.with_inner(|inner| {
        let _ = inner.begin_eviction(pid, Reclaim::default());
    });
    planner.eviction_tier_full(pid, "kv to LocalDisk copy: the tier below is full: ...");
    assert_eq!(
        planner.stats.eviction_tier_full.load(Ordering::Relaxed),
        1,
        "said by name"
    );
    planner.with_inner(|inner| {
        assert_eq!(
            inner.procs[&pid].state,
            Residency::Resident,
            "kept, resident"
        );
        assert!(!inner.killing.contains(&pid), "not failed");
        assert!(
            inner.host_swap_blocked.contains(&pid),
            "no victim until the pool moves"
        );
        assert!(inner.evicting.is_empty(), "its eviction is settled");
    });
    // The pool moves (a fire lands): the block lapses.
    planner.stats.fires_landed.fetch_add(1, Ordering::Relaxed);
    planner.lapse_blocks();
    planner.with_inner(|inner| {
        assert!(
            !inner.host_swap_blocked.contains(&pid),
            "a candidate again once the pool moved"
        );
    });
}

// ---------------------------------------------------------------------------
// Replays of field stalls.
//
// A stall's state as its stall line records it (the head and its need, its
// refusal, the free chunks, which processes' slots hold which chunks, who is
// resident and who evicted, the queue) is rebuilt here as a pool and a
// planner, and the planner's passes are run to a fixpoint. The progress
// invariant: once the passes settle, the head is served or something is in
// flight (an eviction, a move, a restore) that will change the generation. A
// settled state with the head waiting and nothing in flight fails, naming
// the head and its need. A new field stall is added as one more snapshot.
// ---------------------------------------------------------------------------

/// What a process was doing in the stall's state.
#[derive(Clone, Copy)]
enum SnapWait {
    /// Queued as a restore.
    Restore,
}

/// A process of the stall's state, by its place in [`StallSnapshot::procs`].
#[derive(Clone)]
struct SnapProc {
    state: Residency,
    queued: Option<SnapWait>,
    /// Its last refusal (`roles_short` / `bind_room`): run and pieces.
    refused: Option<(u32, u32)>,
    /// The free runs of the refusal's length its refusal left
    /// (`roles_short_free`), and whether it was refused with nothing else
    /// in flight (`roles_short_quiet`).
    refused_free: Option<u32>,
    quiet: bool,
}

impl SnapProc {
    fn resident() -> Self {
        Self {
            state: Residency::Resident,
            queued: None,
            refused: None,
            refused_free: None,
            quiet: false,
        }
    }

    fn evicted_restore() -> Self {
        Self {
            state: Residency::Evicted,
            queued: Some(SnapWait::Restore),
            ..Self::resident()
        }
    }
}

/// A stall's state, as its stall line records it.
struct StallSnapshot {
    /// The run that stalled, for the failure message.
    name: &'static str,
    /// The state chunks the pool holds (`state_limit`).
    chunks: u32,
    /// The chunks free now, and the budget's headroom.
    free: Vec<u32>,
    headroom: Option<u32>,
    /// Host slots (0: no host tier) and disk slots free.
    host: u32,
    disk_free: u32,
    procs: Vec<SnapProc>,
    /// Chunks held: the chunk, the slots it holds, and each holder's share
    /// (by its place in `procs`). One resident holding a chunk whole is its
    /// kv; anything else is shared slots.
    #[allow(clippy::type_complexity)]
    held: Vec<(u32, u32, Vec<(usize, u32)>)>,
    /// The queue's head, by its place in `procs`.
    head: usize,
    /// Whether a move down of evicted processes' state takes the kv they
    /// left on the device (the store's sweep).
    sweeps_shared: bool,
    /// The chunks the head's own restore retakes, single chunks (its
    /// unpark need, `RunNeed([(1, own.len())])`): those free it takes first.
    own: Vec<u32>,
}

/// Rebuilds `snap` as a pool and a planner and runs the planner's passes to
/// a fixpoint; `Err` names the head and its need where the state settles
/// with the head waiting and nothing in flight.
async fn replay(snap: &StallSnapshot) -> Result<(), String> {
    let model = crate::store::registry::register_model(16, &[8], &[4]);
    let pool = Arc::new(BindRoomPool {
        model,
        ..BindRoomPool::new(snap.chunks, 0..0, snap.host)
    });
    pool.free.lock().extend(snap.free.iter().copied());
    *pool.headroom.lock() = snap.headroom;
    pool.disk_free.store(snap.disk_free, Ordering::Relaxed);
    pool.sweeps_shared
        .store(snap.sweeps_shared, Ordering::Relaxed);
    pool.own.lock().extend(snap.own.iter().copied());
    let planner = Arc::new(ResidencyPlanner::new(pool.clone() as Arc<dyn PoolPort>));
    let pids: Vec<ProcessId> = snap.procs.iter().map(|_| ProcessId::new_v4()).collect();
    for &pid in &pids {
        planner.register(pid);
        planner.note_admitted(pid);
    }
    for (chunk, used, holders) in &snap.held {
        let whole_resident = matches!(holders.as_slice(), [(at, slots)]
            if *slots >= *used && snap.procs[*at].state == Residency::Resident);
        let by: Vec<(ProcessId, u32)> = holders
            .iter()
            .map(|&(at, slots)| (pids[at], slots))
            .collect();
        if whole_resident {
            pool.kv.lock().push((*chunk, by[0].0));
        } else {
            pool.shared.lock().push(super::pool::ChunkHeld {
                chunk: *chunk,
                used: *used,
                by,
            });
        }
    }
    let keys: Vec<Option<EntryKey>> = planner.with_inner(|inner| {
        snap.procs
            .iter()
            .zip(&pids)
            .map(|(snap_proc, &pid)| {
                let proc = inner.procs.get_mut(&pid).unwrap();
                proc.state = snap_proc.state;
                proc.roles_short = snap_proc.refused.map(|(run, pieces)| PendingBind {
                    singles: 0,
                    run,
                    pieces,
                    pages: run * pieces,
                });
                proc.bind_room = proc.roles_short;
                proc.roles_short_free = snap_proc.refused_free;
                proc.roles_short_quiet = snap_proc.quiet;
                snap_proc.queued.map(|wait| {
                    inner.enqueue(
                        pid,
                        match wait {
                            SnapWait::Restore => WaitKind::Restore {
                                demand: Demand::default(),
                            },
                        },
                    )
                })
            })
            .collect()
    });
    let head = pids[snap.head];
    let head_key = keys[snap.head];
    // The passes, to a fixpoint: an unmoved generation for a while, with
    // whatever moves the pool's moves land landed.
    let (mut last, mut steady) = (0u64, 0u32);
    for _ in 0..5000 {
        planner.plan();
        crate::rt::yield_now().await;
        pool.land_moves(&planner);
        let generation = planner.generation();
        if generation == last {
            steady += 1;
            if steady >= 200 {
                break;
            }
        } else {
            (last, steady) = (generation, 0);
        }
    }
    planner.with_inner(|inner| {
        let served = inner
            .procs
            .get(&head)
            .is_none_or(|proc| proc.state == Residency::Resident)
            || head_key.is_some_and(|key| !inner.queue.contains_key(&key));
        if served || !inner.nothing_in_flight() {
            return Ok(());
        }
        let proc = &inner.procs[&head];
        let (plan, _) = head_key.map_or_else(
            || (String::new(), String::new()),
            |key| inner.plan_fields(key),
        );
        Err(format!(
            "{}: the head {head} waits with nothing in flight: state {:?}, refused {:?} \
             (free runs it left {:?}), plan {plan}; free chunks {:?}, moved {:?}",
            snap.name,
            proc.state,
            proc.roles_short.map(|need| (need.run, need.pieces)),
            proc.roles_short_free,
            pool.free.lock(),
            pool.moved.lock(),
        ))
    })
}

/// A prompt-prefix page seven evicted forks share stays on the device (chunk
/// 4, one slot, two refs each), the restore head among them short of a
/// thirteenth single chunk with twelve free, the forks no candidates and
/// nothing in flight.
fn stall_shared_prefix_page_left() -> StallSnapshot {
    let mut procs = vec![SnapProc::evicted_restore(); 7];
    procs[0].refused = Some((1, 1));
    procs[0].refused_free = Some(12);
    StallSnapshot {
        name: "a shared prefix page left by evicted forks",
        chunks: 22,
        free: (5..17).collect(),
        headroom: Some(12),
        host: 0,
        disk_free: 4014,
        held: vec![(4, 1, (0..7).map(|at| (at, 2)).collect())],
        procs,
        head: 0,
        sweeps_shared: true,
        own: (5..17).chain([4]).collect(),
    }
}

/// The restore head refused PendingBindShort (run 1) while others' takes raced
/// it, one free run left and its placement standing in that room, nothing in
/// flight and no event coming. Beside it a resident candidate holding slots
/// across fifteen chunks, ten processes' prompt prefix sharing chunk 1.
fn stall_head_beside_a_resident_candidate() -> StallSnapshot {
    // 0: resident, the candidate; 1: the head; 2: an evicted process
    // holding slots beside them; 3..=9: the prefix's other sharers.
    let mut procs = vec![SnapProc::resident()];
    procs.push(SnapProc {
        refused: Some((1, 1)),
        refused_free: Some(1),
        ..SnapProc::evicted_restore()
    });
    procs.extend(std::iter::repeat_n(SnapProc::evicted_restore(), 8));
    let all: Vec<(usize, u32)> = (0..10).map(|at| (at, 168)).collect();
    let mut chunk3: Vec<(usize, u32)> = (0..10).map(|at| (at, 1)).collect();
    chunk3[1].1 = 2;
    StallSnapshot {
        name: "a head beside a resident candidate",
        chunks: 22,
        free: vec![19],
        headroom: Some(1),
        host: 0,
        disk_free: 4014,
        held: vec![
            (1, 1680, all),
            (3, 11, chunk3),
            (6, 9, vec![(0, 1), (2, 8)]),
            (7, 599, vec![(0, 96), (1, 262), (2, 241)]),
            (8, 6, vec![(0, 2), (1, 2), (2, 2)]),
            (10, 9, vec![(0, 2), (1, 4)]),
            (11, 8, vec![(0, 3)]),
            (12, 9, vec![(0, 5), (2, 4)]),
            (13, 9, vec![(0, 2), (2, 4)]),
            (15, 3, vec![(0, 3)]),
            (16, 9, vec![(0, 1), (1, 4), (2, 1)]),
            (17, 9, vec![(0, 1), (2, 8)]),
            (18, 9, vec![(0, 1), (2, 8)]),
            (20, 9, vec![(0, 9)]),
            (21, 9, vec![(0, 5), (2, 4)]),
        ],
        procs,
        head: 1,
        sweeps_shared: true,
        own: Vec::new(),
    }
}

#[tokio::test(flavor = "current_thread")]
async fn replay_a_shared_prefix_page_left_by_evicted_forks_leaves_no_head_waiting() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    replay(&stall_shared_prefix_page_left()).await.unwrap();
}

#[tokio::test(flavor = "current_thread")]
async fn replay_a_refused_head_beside_a_resident_candidate_is_not_left_waiting() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    replay(&stall_head_beside_a_resident_candidate())
        .await
        .unwrap();
}

/// A store whose move down of evicted processes' state leaves their kv on the
/// device: the same state settles with the head waiting and nothing in flight,
/// which the invariant names.
#[tokio::test(flavor = "current_thread")]
async fn replay_names_a_head_left_waiting_when_shared_kv_is_not_swept() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let snap = StallSnapshot {
        sweeps_shared: false,
        ..stall_shared_prefix_page_left()
    };
    let err = replay(&snap)
        .await
        .expect_err("the head waits with nothing in flight");
    assert!(err.contains("waits with nothing in flight"), "{err}");
}

/// A process the policy holds below its floor is never restored, nor any
/// room held for it, on any path: a forced pass (the progress invariant's)
/// plans moves only, through the victim set in the policy's order.
#[tokio::test(flavor = "current_thread")]
async fn a_forced_pass_never_restores_or_reserves_for_a_held_process() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let pool = Arc::new(BindRoomPool::new(8, 0..0, 64));
    pool.free.lock().extend(0..8);
    let planner = Arc::new(ResidencyPlanner::new(pool.clone() as Arc<dyn PoolPort>));
    let held = ProcessId::new_v4();
    planner.register(held);
    planner.note_admitted(held);
    planner.with_inner(|inner| {
        let proc = inner.procs.get_mut(&held).unwrap();
        proc.state = Residency::Evicted;
        proc.held = true;
        inner.enqueue(
            held,
            WaitKind::Restore {
                demand: Demand::default(),
            },
        );
    });
    planner.force_moves.store(true, Ordering::Release);
    planner.plan();
    assert_eq!(
        planner.stats.restores.load(Ordering::Relaxed),
        0,
        "never restored"
    );
    assert_eq!(
        planner.with_inner(|inner| inner.procs[&held].state),
        Residency::Evicted,
        "still held, evicted"
    );
}

/// A restore head, need [(7, 2), (2, 2)], its own takes opening four chunks
/// (its two runs of two), the placement standing two runs of seven after them
/// while its refusal found one (PendingBindShort { run: 7, pieces: 2,
/// free_runs_after_own_unpark: 1 }), nothing in flight, eighteen residents'
/// chunks emptiable around: three free runs of seven, the head's own four in
/// the first, the rest held whole by residents. `quiet`: refused with nothing
/// else in flight (the placement's own mismatch) or raced (another head's take
/// between its serve and its unpark, which the reservation prevents).
fn stall_two_long_runs_refused(quiet: bool) -> StallSnapshot {
    let residents = 18usize;
    let mut procs = vec![SnapProc {
        refused: Some((7, 2)),
        refused_free: Some(21),
        quiet,
        ..SnapProc::evicted_restore()
    }];
    procs.extend(std::iter::repeat_n(SnapProc::resident(), residents));
    let free: Vec<u32> = (0..7).chain(10..17).chain(20..27).collect();
    #[allow(clippy::type_complexity)]
    let held: Vec<(u32, u32, Vec<(usize, u32)>)> = (0..54u32)
        .filter(|chunk| !free.contains(chunk))
        .enumerate()
        .map(|(at, chunk)| (chunk, 9, vec![(1 + at % residents, 9)]))
        .collect();
    StallSnapshot {
        name: "two long runs refused",
        chunks: 54,
        free,
        headroom: Some(21),
        host: 0,
        disk_free: 4000,
        held,
        procs,
        head: 0,
        sweeps_shared: true,
        own: vec![0, 1, 2, 3],
    }
}

#[tokio::test(flavor = "current_thread")]
async fn replay_a_raced_refusal_of_two_long_runs_leaves_no_head_waiting() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    replay(&stall_two_long_runs_refused(false)).await.unwrap();
}

#[tokio::test(flavor = "current_thread")]
async fn replay_a_quiet_refusal_of_two_long_runs_leaves_no_head_waiting() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    replay(&stall_two_long_runs_refused(true)).await.unwrap();
}

/// A fire held at a bind the store has not served is no fire in flight:
/// a head waiting behind it with nothing else under way is a stall the
/// invariant sees, never "waits for the restored one's bind to fire".
#[test]
fn a_fire_held_at_its_bind_is_not_in_flight() {
    let planner = Arc::new(ResidencyPlanner::new(Arc::new(RacePool::new(8))));
    let pid = ProcessId::new_v4();
    planner.register(pid);
    planner.note_admitted(pid);
    let _fire = planner.fire_in_flight(pid);
    assert!(
        !planner.with_inner(|inner| inner.nothing_in_flight()),
        "a fire submitted is"
    );
    planner.with_inner(|inner| inner.procs.get_mut(&pid).unwrap().bind_waiting = true);
    assert!(
        planner.with_inner(|inner| inner.nothing_in_flight()),
        "one held at its bind is not"
    );
}

/// Every tier full, the head with no move left: the victim (here named,
/// as an eviction whose copy found the tier below full names it) fails by
/// name with every tier's room ([`PlannerError::TiersFull`]), its waits
/// ending with it (its next ask and its wait for residency both), and no
/// one else fails.
#[tokio::test(flavor = "current_thread")]
async fn every_tier_full_fails_the_lowest_resident_by_name() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let pool = Arc::new(BindRoomPool::new(8, 0..0, 64));
    let planner = Arc::new(ResidencyPlanner::new(pool.clone() as Arc<dyn PoolPort>));
    let (head, older, younger) = (
        ProcessId::new_v4(),
        ProcessId::new_v4(),
        ProcessId::new_v4(),
    );
    for pid in [head, older, younger] {
        planner.register(pid);
        planner.note_admitted(pid);
    }
    planner.with_inner(|inner| {
        inner.enqueue(
            head,
            WaitKind::Restore {
                demand: Demand::default(),
            },
        );
        inner.procs.get_mut(&head).unwrap().state = Residency::Evicted;
    });
    assert!(planner.fail_tiers_full(Some(younger)), "one fails");
    let Err(error) = planner
        .acquire(
            younger,
            younger,
            Demand {
                kv_pages: 1,
                ..Demand::default()
            },
        )
        .await
    else {
        panic!("the lowest in the order fails");
    };
    assert!(matches!(error, PlannerError::TiersFull { .. }), "{error}");
    assert!(error.to_string().contains("every tier is full"), "{error}");
    // Its stable code leads its text, read by machine past the worker and
    // the gateway (`gateway::ingress::compat`'s `coded`).
    assert_eq!(error.code(), Some(super::TIERS_FULL));
    assert!(error.to_string().starts_with("[tiers_full] "), "{error}");
    let refused = PlannerError::AdmissionRefused {
        need: 9,
        device: (0, 8),
        host: (0, 0),
        disk: (0, 0),
    };
    assert_eq!(refused.code(), Some(super::ADMISSION_REFUSED));
    assert!(
        refused.to_string().starts_with("[admission_refused] "),
        "{refused}"
    );
    // Wrapped in context (a pipeline's, a guest's), the code still leads:
    // found by type in an error chain, or from the planner's record of
    // what it handed the process, never by reading the text.
    let wrapped = anyhow::Error::new(refused).context("fire: acquire 9 pages");
    let found = wrapped
        .chain()
        .find_map(|cause| cause.downcast_ref::<PlannerError>())
        .expect("found by type");
    let led = found.lead(format!("{wrapped:#}"));
    assert!(
        led.starts_with("[admission_refused] fire: acquire 9 pages: "),
        "{led}"
    );
    assert_eq!(found.lead(led.clone()), led, "led once");
    assert_eq!(
        planner.handed(younger),
        Some(error),
        "the planner keeps what it handed"
    );
    let led = planner
        .handed(younger)
        .unwrap()
        .lead(format!("fire: {error}"));
    assert!(led.starts_with("[tiers_full] fire: [tiers_full] "), "{led}");
    assert_eq!(
        planner.wait_resident(younger).await,
        Err(error),
        "its waits end with it"
    );
    // The head and the older resident go on.
    assert!(planner.with_inner(
        |inner| !inner.failed.contains_key(&head) && !inner.failed.contains_key(&older)
    ));
}

/// Ten processes' fires in one batch, refused for room and held, each
/// keeping its state for a fire that lacks what the others keep: nobody was
/// a victim, and the batch went again for good. The last in the policy's
/// order gives way: its fire is taken back from the scheduler, its lease with
/// it, and it is evicted. One at a time, none twice before a fire lands, and
/// never the first, whom it is done for; nor the queue's head.
#[tokio::test(flavor = "current_thread")]
async fn of_ten_whose_fires_are_held_for_room_the_last_gives_way() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let model = crate::store::registry::register_model(16, &[64], &[2]);
    let pool = RacePool {
        rs_model: Some(model),
        ..RacePool::with_swap(8, 64)
    };
    let scheduler = pool.held_fires.clone();
    let planner = Arc::new(ResidencyPlanner::new(Arc::new(pool) as Arc<dyn PoolPort>));
    let ten: Vec<Leaving> = (0..10).map(|_| leaving(&planner, model, false)).collect();
    let pids: Vec<ProcessId> = ten.iter().map(|one| one.pid).collect();
    crate::rt::test_clock::start();
    for one in &ten {
        let lease = one.ws.fire_lease().expect("a fire leases its set");
        let fire = planner.fire_in_flight(one.pid);
        let held = planner.fire_held_for_room(one.pid);
        // Its pipeline's next fire, reserved and queued behind it.
        let next = planner.fire_in_flight(one.pid);
        let behind = planner.fire_behind_held(one.pid);
        scheduler
            .lock()
            .insert(one.pid, vec![Box::new((held, fire, next, behind, lease))]);
    }
    let evicting =
        || planner.with_inner(|inner| inner.evicting.keys().copied().collect::<Vec<_>>());
    planner.tick();
    assert!(evicting().is_empty(), "they go again by themselves first");
    crate::rt::test_clock::advance(super::in_flight::HELD_WHILE);
    planner.tick();
    crate::rt::test_clock::advance(super::in_flight::HELD_WHILE);
    planner.tick();
    assert_eq!(evicting(), [pids[9]], "the last, and one at a time");
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }
    assert!(!scheduler.lock().contains_key(&pids[9]), "taken back");
    assert_eq!(scheduler.lock().len(), 9, "no other's");
    assert!(!planner.room_held(pids[9]));

    // Its move ended, and still no fire landed: the next, down to the first.
    let parked = |pid: ProcessId, state| {
        planner.with_inner(|inner| {
            inner.settle_eviction(pid);
            inner.procs.get_mut(&pid).unwrap().state = state;
        });
    };
    parked(pids[9], Residency::Evicted);
    planner.tick();
    assert!(evicting().is_empty(), "what it freed is tried first");
    // Its restore, alone in the queue, waits for the fire it was done for.
    let restore = planner.with_inner(|inner| {
        let demand = Demand {
            kv_pages: 2,
            rs: RsUnits::default(),
        };
        let key = inner.enqueue(pids[9], WaitKind::Restore { demand });
        assert!(inner.unmet_head().is_none());
        key
    });
    planner.with_inner(|inner| inner.queue.remove(&restore));
    let tried = |of: &[ProcessId]| of.iter().copied().collect::<HashSet<_>>();
    let next =
        |of: &[ProcessId]| planner.with_inner(|inner| inner.held_fire_to_take_back(&tried(of)));
    assert_eq!(next(&pids[9..]), Some((pids[8], pids[0])));
    assert_eq!(next(&pids[1..]), None, "never the first");
    // One that could fire: what it frees comes.
    let alone = || planner.with_inner(|inner| inner.only_held_fires_move());
    assert!(alone());
    parked(pids[9], Residency::Resident);
    assert!(!alone(), "another moves");
    parked(pids[9], Residency::Evicted);

    // With a head in the queue it is done for the head, never by it.
    let ask = |pid| {
        planner.with_inner(|inner| {
            inner.enqueue(
                pid,
                allocation(Demand {
                    kv_pages: 2,
                    rs: RsUnits::default(),
                }),
            )
        })
    };
    ask(pids[8]);
    assert_eq!(next(&pids[9..]), Some((pids[7], pids[8])));
    assert_eq!(
        next(&pids[1..]),
        Some((pids[0], pids[8])),
        "all but the head"
    );
    crate::rt::test_clock::stop();
    drop(ten);
}

/// A process alone on the device whose fire the pool has no page for is
/// refused by name, for good, with no one but the scheduler asking: nobody
/// waits in the queue, and nothing else happens to wake the planner.
#[tokio::test(flavor = "current_thread")]
async fn a_lone_process_whose_fire_finds_no_page_is_refused_for_good() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let model = crate::store::registry::register_model(16, &[64], &[2]);
    let pool = RacePool {
        rs_model: Some(model),
        ..RacePool::with_swap(8, 64)
    };
    let planner = Arc::new(ResidencyPlanner::new(Arc::new(pool) as Arc<dyn PoolPort>));
    planner.arm_drain_task();
    let one = leaving(&planner, model, false);
    // The drain task has seen to what registering said, and sleeps.
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }
    let _fire = planner.fire_in_flight(one.pid);
    let held = planner.fire_held_for_room(one.pid);
    let why = ::engine::Error::Exhausted {
        resource: "kv_pages",
        wanted: 1,
        available: 0,
    };
    let failed = || planner.with_inner(|inner| inner.failed.get(&one.pid).copied());
    for _ in 0..150 {
        held.refused(true, &why.to_string());
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        if failed().is_some() {
            break;
        }
    }
    let why = failed().expect("its fire is not tried for ever");
    assert_eq!(why.code(), Some("never_fits"), "{why}");
}

/// No held fire is without an end: over fleets of any size and room, each
/// process holding chunks and a fire or two that lack some, the tiers below
/// with room or without, every one lands or its process fails by name: for
/// good exactly where it would not fit the pool with its process alone, else
/// for its client to ask again, and that only where no tier takes another. The
/// scheduler tries each fire by itself on every beat; those that gave way
/// come back, with their fires, once none is held and their chunks stand free.
#[tokio::test(flavor = "current_thread")]
async fn every_fire_held_for_room_lands_or_fails_by_name() {
    struct Lane {
        one: Leaving,
        holds: u32,
        asks: u32,
        resident: bool,
        fire: Option<(RoomHeldFire, Option<RoomHeldFire>)>,
    }
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let model = crate::store::registry::register_model(16, &[64], &[2]);
    let mut seed = 5u64;
    let mut draw = |n: u32| {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        u32::try_from((seed >> 33) % u64::from(n)).unwrap()
    };
    crate::rt::test_clock::start();
    let (mut landed, mut failed) = (0, 0);
    let mut again = 0;
    for fleet in 0..400 {
        let host = if fleet % 2 == 0 { 64 } else { draw(6) };
        let pool = Arc::new(RacePool {
            rs_model: Some(model),
            ..RacePool::with_swap(8, host)
        });
        let planner = Arc::new(ResidencyPlanner::new(pool.clone() as Arc<dyn PoolPort>));
        let mut lanes: Vec<Lane> = (0..1 + draw(8))
            .map(|_| Lane {
                one: leaving(&planner, model, false),
                holds: 1 + draw(6),
                asks: 1 + draw(8),
                resident: true,
                fire: None,
            })
            .collect();
        let total = lanes.iter().map(|lane| lane.holds).sum::<u32>() + draw(4);
        for beat in 0.. {
            assert!(beat < 400, "fleet {fleet}: {} held for good", lanes.len());
            let used = |lanes: &[Lane]| -> u32 {
                let resident = lanes.iter().filter(|lane| lane.resident);
                resident.map(|lane| lane.holds).sum()
            };
            let mut free = total - used(&lanes);
            for lane in &lanes {
                let others = used(&lanes) - lane.holds * u32::from(lane.resident);
                pool.others.lock().insert(lane.one.pid, others);
            }
            let mut gone = Vec::new();
            let held = lanes.iter().any(|lane| lane.fire.is_some());
            for (at, lane) in lanes.iter_mut().enumerate() {
                let pid = lane.one.pid;
                if let Some(why) = planner.with_inner(|inner| inner.failed.get(&pid).copied()) {
                    let never = lane.holds + lane.asks > total;
                    let code = if never { "never_fits" } else { "tiers_full" };
                    assert_eq!(why.code(), Some(code), "fleet {fleet}: {why}");
                    assert!(never || host < 16, "fleet {fleet}: another could give way");
                    failed += u32::from(never);
                    again += u32::from(!never);
                    gone.push(at);
                    continue;
                }
                let evicting = planner.with_inner(|inner| inner.evicting.contains_key(&pid));
                if evicting {
                    lane.fire = None;
                    lane.resident = false;
                    planner.with_inner(|inner| {
                        inner.settle_eviction(pid);
                        inner.procs.get_mut(&pid).unwrap().state = Residency::Evicted;
                    });
                    free += lane.holds;
                } else if !lane.resident && !held && free >= lane.holds {
                    lane.resident = true;
                    planner.with_inner(|inner| {
                        inner.procs.get_mut(&pid).unwrap().state = Residency::Resident;
                    });
                    free -= lane.holds;
                }
                if !lane.resident {
                    continue;
                }
                if free >= lane.asks {
                    // It lands, its process ends, and its chunks are free.
                    lane.fire = None;
                    drop(planner.fire_in_flight(pid));
                    landed += 1;
                    gone.push(at);
                    continue;
                }
                let (fire, second) = lane.fire.get_or_insert_with(|| {
                    let hold = || planner.fire_held_for_room(pid);
                    (hold(), (at % 2 == 1).then(hold))
                });
                let why = |wanted: u32| {
                    let (wanted, available) = (wanted.into(), free.into());
                    let short = ::engine::Error::Exhausted {
                        resource: "chunks",
                        wanted,
                        available,
                    };
                    short.to_string()
                };
                // Beside others first, then each by itself, the second fire
                // of a process some beats after its first.
                fire.refused(beat % 7 > 1, &why(lane.asks));
                if let Some(second) = second {
                    second.refused(beat % 7 > 3, &why(1));
                }
            }
            for at in gone.into_iter().rev() {
                let lane = lanes.remove(at);
                drop(lane.fire);
                terminate(&planner, lane.one);
            }
            if lanes.is_empty() {
                break;
            }
            crate::rt::test_clock::advance(Duration::from_millis(50));
            planner.tick();
        }
    }
    crate::rt::test_clock::stop();
    assert!(
        landed > 300 && failed > 20 && again > 20,
        "{landed} landed, {failed} never fit, {again} may ask again"
    );
}

/// The field stall (Qwen3-30B-A3B on Metal under a 2 GiB budget, 900-word
/// chats at 8 at once): the shard's target fell under what the runtime
/// had granted, the vm flush of a frame's pages was refused for room, and
/// the scheduler held its fires to go again once room came. The planner
/// evicted a process whose fire was among them; the eviction waited for
/// that fire's lease, and the fire for the room the eviction was to give:
/// neither ever ended, and every request waited until its client gave up.
///
/// A fire held short of device room makes its process no victim, and an
/// eviction already waiting on its leases is taken back when one of its
/// fires comes to be held: the process stays resident, its sets unfenced,
/// and the planner moves another.
#[tokio::test(flavor = "current_thread")]
async fn an_eviction_waiting_on_a_fire_held_for_room_is_taken_back() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    use futures::FutureExt;
    let model = crate::store::registry::register_model(16, &[64], &[2]);
    let planner = Arc::new(ResidencyPlanner::new(departure_pool(model)));
    let victim = leaving(&planner, model, false);
    let pid = victim.pid;
    // A fire of its has bound its slots and leases its set.
    let lease = victim
        .ws
        .fire_lease()
        .expect("a fire leases the working set");
    planner.with_inner(|inner| {
        inner.begin_eviction(
            pid,
            super::reclaim::Reclaim {
                pages: 2,
                rs: RsUnits::default(),
            },
        );
    });
    let mut evicting = std::pin::pin!(super::exec::evict(planner.clone(), pid));
    assert!(
        evicting.as_mut().now_or_never().is_none(),
        "the eviction waits for its fire to land"
    );
    // The vm flush of that fire's pages is refused for room: the scheduler
    // holds it, to go again once room comes, its lease kept.
    let held = planner.fire_held_for_room(pid);
    assert!(
        evicting.as_mut().now_or_never().is_some(),
        "the eviction is taken back, not left waiting on the room it was to give"
    );
    assert!(planner.is_resident(pid), "it stays resident");
    assert!(
        planner.with_inner(|inner| !inner.evicting.contains_key(&pid)),
        "no move of it in flight"
    );
    assert!(
        victim.ws.fire_lease().is_ok(),
        "its set is unfenced: its fires go on"
    );

    // While its fire is held it is no victim; once the fire lands it is.
    // Waiting on its client, it is a victim for anyone.
    planner.with_inner(|inner| inner.procs.get_mut(&pid).unwrap().idle = true);
    let head = ProcessId::new_v4();
    planner.with_inner(|inner| {
        let seq = inner.next_seq;
        inner.next_seq += 1;
        let mut proc = Proc::new(seq);
        proc.admitted = true;
        inner.procs.insert(head, proc);
        inner.enqueue(
            head,
            allocation(Demand {
                kv_pages: 2,
                rs: RsUnits::default(),
            }),
        );
    });
    let members = |planner: &ResidencyPlanner| {
        planner
            .victim_set()
            .expect("the head is short")
            .members
            .iter()
            .map(|victim| victim.pid)
            .collect::<Vec<_>>()
    };
    assert!(
        !members(&planner).contains(&pid),
        "a process whose fire waits for room is no victim"
    );
    drop(held);
    drop(lease);
    assert!(
        members(&planner).contains(&pid),
        "its fire gone, it is a victim again"
    );
}

/// A bind served its room and refused it each time (what it takes and what
/// the planner counts differ) is sent a few times and then sleeps until the
/// room changes: a chunk come free, by whatever gave it, has it go again.
#[tokio::test(flavor = "current_thread")]
async fn a_bind_refused_the_room_it_is_served_sleeps_until_the_room_changes() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let pool = Arc::new(BindRoomPool::new(8, 0..0, 64));
    pool.free.lock().extend([0, 1, 2, 4]);
    let planner = Arc::new(ResidencyPlanner::new(pool.clone() as Arc<dyn PoolPort>));
    let pid = ProcessId::new_v4();
    planner.register(pid);
    planner.note_admitted(pid);
    let sent = Arc::new(AtomicU32::new(0));
    let (p, tries, gives) = (planner.clone(), sent.clone(), pool.clone());
    let bind = crate::rt::spawn(async move {
        loop {
            p.wait_bind_room(pid, 3, 1, 0)
                .await
                .expect("its room stands");
            tries.fetch_add(1, Ordering::Relaxed);
            // Refused, and what it had taken given back.
            gives.gives.fetch_add(1, Ordering::Relaxed);
            if gives.free.lock().len() > 6 {
                return;
            }
        }
    });
    let settle = async || {
        for _ in 0..200 {
            planner.poke();
            crate::rt::yield_now().await;
        }
        sent.load(Ordering::Relaxed)
    };
    let first = settle().await;
    assert!((2..=3).contains(&first), "sent {first} times, then sleeps");
    assert_eq!(settle().await, first, "asleep on the same room");
    // A finished process, a parked one, a cache let go: chunks come free, or
    // room inside them, and it goes again each time.
    for (what, chunk) in [
        ("a chunk", Some(5)),
        ("room inside one", None),
        ("another", Some(6)),
    ] {
        let before = sent.load(Ordering::Relaxed);
        pool.free.lock().extend(chunk);
        pool.gives.fetch_add(1, Ordering::Relaxed);
        planner.pages_freed();
        let after = settle().await;
        assert!(after > before, "{what} came free and it slept on");
        assert_eq!(settle().await, after, "{what}: then asleep again");
    }
    pool.free.lock().push(7);
    pool.gives.fetch_add(1, Ordering::Relaxed);
    planner.pages_freed();
    settle().await;
    bind.await.expect("served in the end");
}

/// A bind waits for the most it opens, which beside what it holds itself may
/// never stand free, though its small parts would go into chunks open
/// already: with nothing else to move it is sent on what room there is, once
/// for each room it has not been refused in.
#[tokio::test(flavor = "current_thread")]
async fn a_bind_with_no_other_move_is_sent_on_the_room_there_is() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let pool = Arc::new(BindRoomPool::new(8, 0..0, 64));
    pool.free.lock().extend([0, 1]);
    let planner = Arc::new(ResidencyPlanner::new(pool.clone() as Arc<dyn PoolPort>));
    let pid = ProcessId::new_v4();
    planner.register(pid);
    planner.note_admitted(pid);
    let sent = Arc::new(AtomicU32::new(0));
    let (p, tries, room) = (planner.clone(), sent.clone(), pool.clone());
    // It asks four chunks, and three hold it.
    let bind = crate::rt::spawn(async move {
        while room.free.lock().len() < 3 {
            p.wait_bind_room(pid, 1, 4, 0).await.expect("sent");
            tries.fetch_add(1, Ordering::Relaxed);
        }
    });
    let settle = async || {
        for _ in 0..200 {
            planner.poke();
            crate::rt::yield_now().await;
        }
    };
    settle().await;
    assert_eq!(sent.load(Ordering::Relaxed), 0, "refused in this room");
    pool.free.lock().push(2);
    pool.gives.fetch_add(1, Ordering::Relaxed);
    planner.pages_freed();
    settle().await;
    assert_eq!(sent.load(Ordering::Relaxed), 1);
    futures::FutureExt::now_or_never(bind)
        .expect("bound")
        .unwrap();
}
