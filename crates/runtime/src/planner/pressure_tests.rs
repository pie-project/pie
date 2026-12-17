//! The pressure bucket the default cluster policy places by: room only
//! idle work or idle cache holds, on the device or below it, never
//! saturates it.

use super::*;

use std::collections::HashSet;
use std::sync::Arc;

use crate::store::kv::page_table::PhysicalKvPageId;
use crate::store::rs::RsUnits;

/// The default cluster policy's full mark (`FULL_PRESSURE`).
const SATURATED: u8 = 240;

/// Each tier's `(free, total)` and what of it only idle cache holds.
#[derive(Default)]
struct TierPool {
    device: (u32, u32),
    device_cache: u32,
    host: (u32, u32),
    rs_host: (RsUnits, RsUnits),
    disk: (u32, u32),
    host_cache: u32,
    disk_cache: u32,
    /// The capacity census (none: no gate).
    census: Option<super::pool::CapacityCensus>,
}

impl PoolPort for TierPool {
    fn prepare_demote_now(&self) -> Option<crate::store::kv::KvResidencyTxn> {
        None
    }
    fn drop_disallowed(&self) -> usize {
        0
    }
    fn chunk_stats(&self) -> ChunkStats {
        ChunkStats {
            pages: self.device,
            rs: Default::default(),
        }
    }
    fn host_stats(&self) -> (u32, u32) {
        self.host
    }
    fn disk_stats(&self) -> (u32, u32) {
        self.disk
    }
    fn rs_host_stats(&self) -> (RsUnits, RsUnits) {
        self.rs_host
    }
    fn reclaim_idle(&self, _: super::pool::IdleShort) -> super::pool::IdleReclaim {
        super::pool::IdleReclaim::default()
    }
    fn reclaimable_idle(&self) -> u32 {
        self.device_cache
    }
    fn idle_below_device(&self) -> (u32, u32) {
        (self.host_cache, self.disk_cache)
    }
    fn suspend_capable(&self) -> bool {
        self.host.1 > 0
    }
    fn locus(&self) -> (usize, usize) {
        (0, 0)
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
    fn capacity_census(&self) -> Option<super::pool::CapacityCensus> {
        self.census
    }
}

fn bucket(pool: TierPool) -> u8 {
    ResidencyPlanner::new(Arc::new(pool) as Arc<dyn PoolPort>).kv_pressure_bucket()
}

/// A bounded host tier's shape: 1350 host and 5400 disk pages.
const HOST: u32 = 1350;
const DISK: u32 = 5400;

#[test]
fn a_new_ask_leaves_the_last_host_window_slot_for_restore() {
    let last_window = RsUnits {
        pages: 1,
        wbuf: 1,
        ..RsUnits::default()
    };
    let total = RsUnits {
        pages: 2,
        ..last_window
    };
    let planner = ResidencyPlanner::new(Arc::new(TierPool {
        rs_host: (last_window, total),
        ..Default::default()
    }));
    let room = planner.swap_room().rs;
    assert_eq!(room.sub(planner.restore_reserve()), RsUnits::default());
}

#[test]
fn host_and_disk_full_of_idle_cache_on_an_idle_worker_admit() {
    let b = bucket(TierPool {
        device: (512, 1024),
        host: (0, HOST),
        disk: (0, DISK),
        host_cache: HOST,
        disk_cache: DISK,
        ..Default::default()
    });
    assert!(
        b < SATURATED,
        "idle cache below the device held a launch: {b}"
    );
    // Device half full, nothing below it live: the device term alone.
    assert_eq!(b, 128);
}

#[test]
fn host_and_disk_full_of_live_pages_still_report_pressure() {
    let b = bucket(TierPool {
        device: (512, 1024),
        host: (0, HOST),
        disk: (0, DISK),
        ..Default::default()
    });
    assert_eq!(b, 255);
    // Cache on the host is room; the disk's live pages still count.
    let b = bucket(TierPool {
        device: (512, 1024),
        host: (0, HOST),
        disk: (0, DISK),
        host_cache: HOST,
        ..Default::default()
    });
    assert_eq!(
        b,
        (f64::from(DISK) / f64::from(HOST + DISK) * 255.0).round() as u8
    );
}

#[test]
fn idle_cache_on_the_device_is_headroom() {
    let full = TierPool {
        device: (0, 1024),
        ..Default::default()
    };
    assert_eq!(bucket(full), 255);
    let b = bucket(TierPool {
        device: (0, 1024),
        device_cache: 1024,
        ..Default::default()
    });
    assert_eq!(b, 0, "a device full of idle cache holds no launch");
}

#[test]
fn kv_shortage_reclaims_recurrent_checkpoints_without_a_segment_walker() {
    use std::sync::Mutex;

    use super::pool::IdleShort;
    use crate::pipeline::fire::rs::{prepare, settle};
    use crate::store::registry::{EngineStores, get, register_model_with_chunks};
    use crate::store::rs::RsGeometry;

    let shared = Arc::new(Mutex::new(crate::store::shared::tests::pool()));
    let engines = [EngineStores {
        shared: Some(shared),
        ..EngineStores::default()
    }];
    let model = register_model_with_chunks(16, &engines);
    {
        let stores = get(model, 0);
        let mut rs = stores.rs.lock().unwrap();
        let ws = rs.create_working_set(RsGeometry {
            state_size: 1024,
            buffer_page_tokens: 16,
        });
        let first = prepare(&mut rs, ws, 1).unwrap();
        settle(&mut rs, first.txn);
        assert!(rs.checkpoint(ws, [1; 32], None).unwrap());
        rs.release_working_set(ws);
    }

    let port = RegistryPool::new(model, 0, false);
    let held = port.reserve_device_up_to(u32::MAX);
    assert!(port.reserve_device(1).is_none());
    let reclaimed = port.reclaim_idle(IdleShort {
        kv_pages: 1,
        ..IdleShort::default()
    });
    assert_eq!(reclaimed.freed, 1);
    port.release_device(port.reserve_device(1).expect("checkpoint frees a KV page"));
    port.release_device(held);

    #[cfg(not(target_arch = "wasm32"))]
    crate::rt::block_on(snapshot_reclaims_idle_recurrent_checkpoint());
}

#[cfg(not(target_arch = "wasm32"))]
async fn snapshot_reclaims_idle_recurrent_checkpoint() {
    use std::sync::Mutex;
    use std::time::Duration;

    use futures::FutureExt;

    use crate::inferlet::process::residency::{
        ProcessResidency, register_residency, unregister_residency,
    };
    use crate::store::kv::working_set::KvSuspendHandle;
    use crate::store::registry::{EngineStores, get, register_model_with_chunks};
    use crate::store::rs::RsGeometry;
    use crate::store::shared::{SharedPool, tests::fixed_facts};

    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let shared = Arc::new(Mutex::new(SharedPool::new(&fixed_facts(), 256).unwrap()));
    let model = register_model_with_chunks(
        16,
        &[EngineStores {
            shared: Some(shared.clone()),
            ..Default::default()
        }],
    );
    let stores = get(model, 0);
    let live = {
        let mut rs = stores.rs.lock().unwrap();
        let ws = rs.create_working_set(RsGeometry {
            state_size: 1024,
            buffer_page_tokens: 4,
        });
        let prepared = rs.prepare_group(ws, true, false, None, None, None).unwrap();
        let epoch = rs.publish_prepared(prepared).unwrap();
        rs.settle(epoch);
        ws
    };
    let port = Arc::new(RegistryPool::new(model, 0, true).with_vm_swap_pages(4096));
    let free_chunks = shared.lock().unwrap().pool().free_chunks();
    let count = u64::from(port.chunks_as_pages(free_chunks - 1));
    let (ws, _) = filled_kv(&mut stores.kv.lock(), count);
    let rs = RsUnits::of(1, 1);
    let demand = Demand { kv_pages: 0, rs };
    let planner = Arc::new(ResidencyPlanner::new(port.clone()));
    assert!(port.rs_stats().0.covers(rs));
    assert!(
        planner
            .acquire_snapshot(ProcessId::new_v4(), demand)
            .await
            .is_none()
    );

    {
        let mut rs = stores.rs.lock().unwrap();
        assert!(rs.checkpoint(live, [9; 32], None).unwrap());
        rs.release_working_set(live);
        rs.retire_idle();
    }
    planner.re_arm_idle_reclaim();
    assert!(port.reserve_rs(rs).is_none());
    let grant = planner
        .acquire_snapshot(ProcessId::new_v4(), demand)
        .await
        .expect("the idle checkpoint makes room for the snapshot");
    assert_eq!(grant.0.remaining_rs(), rs);

    let draw = ProcessId::new_v4();
    let mut residency = ProcessResidency::default();
    residency
        .kv_working_sets
        .insert((model, 0, ws), KvSuspendHandle::detached());
    let residency = Arc::new(Mutex::new(residency));
    register_residency(draw, Arc::downgrade(&residency));
    planner.register(draw);
    planner.note_admitted(draw);
    planner.arm_drain_task();
    let mut ask = std::pin::pin!(planner.acquire(draw, draw, demand));
    match tokio::time::timeout(Duration::from_millis(250), ask.as_mut()).await {
        Err(_) => {}
        Ok(Err(error)) => panic!("a snapshot load holds the room: {error}"),
        Ok(Ok(_)) => panic!("the draw did not wait for the snapshot load"),
    }
    let reading = async move {
        let _load = grant;
        std::future::pending::<()>().await
    };
    assert!(reading.now_or_never().is_none());
    assert!(
        matches!(
            tokio::time::timeout(Duration::from_secs(1), ask).await,
            Ok(Ok(Acquired::Granted(_)))
        ),
        "the draw continues once the load returns its grant"
    );

    let held = port.reserve_device_up_to(u32::MAX);
    let one_page = Demand {
        kv_pages: 1,
        rs: RsUnits::default(),
    };
    {
        let mut draw_ask = std::pin::pin!(planner.acquire(draw, draw, one_page));
        let mut load_ask = std::pin::pin!(planner.acquire_snapshot(ProcessId::new_v4(), one_page));
        assert!(draw_ask.as_mut().now_or_never().is_none());
        assert!(load_ask.as_mut().now_or_never().is_none());
        let victims = planner.victim_set().expect("the draw needs a page");
        assert_eq!(victims.head_pid, draw);
        assert_eq!(
            victims.deficit.pages, 1,
            "a queued snapshot must not fund an eviction through the draw"
        );
    }
    port.release_device(held);
    planner.unregister(draw);
    unregister_residency(draw);
    stores.kv.lock().release_working_set(ws, 0);
}

#[test]
fn a_parked_process_alone_holds_no_launch() {
    let planner = ResidencyPlanner::new(Arc::new(TierPool {
        device: (1024, 1024),
        ..Default::default()
    }) as Arc<dyn PoolPort>);
    let parked = ProcessId::new_v4();
    planner.register(parked);
    planner.with_inner(|inner| {
        inner.procs.get_mut(&parked).unwrap().state = super::proc::Residency::Evicted;
    });
    let b = planner.kv_pressure_bucket();
    assert_eq!(b, 224);
    assert!(b < SATURATED);
}

fn filled_kv(
    kv: &mut crate::store::kv::KvStore,
    n_pages: u64,
) -> (crate::store::kv::page_table::WorkingSetId, Vec<u32>) {
    use crate::store::kv::write::PageCommit;

    let ws = kv.create_working_set();
    kv.reserve(ws, n_pages).unwrap();
    let indexes: Vec<u64> = (0..n_pages).collect();
    let need = kv.write_demand(ws, &indexes).unwrap();
    let mut granted = kv.reserve_device_pages(need).unwrap();
    let prepared = kv
        .prepare_write_reserved(ws, &indexes, &mut granted)
        .unwrap();
    let ids = prepared.targets().iter().map(|t| t.dst().0).collect();
    let commits: Vec<PageCommit> = (0..n_pages)
        .map(|_| PageCommit {
            token_hashes: Vec::new(),
            page_hash: None,
        })
        .collect();
    let epoch = kv.publish_prepared(prepared, &commits).unwrap();
    kv.settle(epoch);
    (ws, ids)
}

#[tokio::test(flavor = "current_thread")]
async fn active_pin_debt_triggers_residency_planner_worker_plex_preemption() {
    use crate::inferlet::process::residency::{
        ProcessResidency, register_residency, unregister_residency,
    };
    use crate::store::kv::working_set::KvSuspendHandle;
    use crate::store::vm::{VmTracker, register_tracker, unregister_tracker};

    let model = crate::store::registry::register_model(16, &[32], &[0]);
    let engine = 0usize;
    let stores = crate::store::registry::get(model, engine);

    struct TrackerGuard(usize);
    impl Drop for TrackerGuard {
        fn drop(&mut self) {
            unregister_tracker(self.0);
        }
    }
    let tracker = Arc::new(VmTracker::new(64));
    register_tracker(engine, Arc::clone(&tracker));
    let _tracker_guard = TrackerGuard(engine);
    // The boot attaches the engine's tracker to its kv store: a suspend
    // is told to the shard through it.
    crate::store::registry::with_kv_lock(&stores.kv, "test-attach-vm", |kv| {
        kv.attach_vm_tracker(Arc::clone(&tracker));
    });

    struct LocatedPool {
        locus: (usize, usize),
    }
    impl PoolPort for LocatedPool {
        fn prepare_demote_now(&self) -> Option<crate::store::kv::KvResidencyTxn> {
            None
        }
        fn drop_disallowed(&self) -> usize {
            0
        }
        fn chunk_stats(&self) -> ChunkStats {
            ChunkStats {
                pages: (4, 32),
                rs: Default::default(),
            }
        }
        fn host_stats(&self) -> (u32, u32) {
            (32, 32)
        }
        fn disk_stats(&self) -> (u32, u32) {
            (0, 0)
        }
        fn rs_host_stats(&self) -> (RsUnits, RsUnits) {
            Default::default()
        }
        fn reclaim_idle(&self, _: super::pool::IdleShort) -> super::pool::IdleReclaim {
            Default::default()
        }
        fn reclaimable_idle(&self) -> u32 {
            0
        }
        fn idle_below_device(&self) -> (u32, u32) {
            (0, 0)
        }
        fn suspend_capable(&self) -> bool {
            true
        }
        fn locus(&self) -> (usize, usize) {
            self.locus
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

    let planner = Arc::new(ResidencyPlanner::new(Arc::new(LocatedPool {
        locus: (model, engine),
    }) as Arc<dyn PoolPort>));

    let alloc_proc = |pid: ProcessId,
                      seq: u64,
                      n_pages: u64|
     -> (Arc<std::sync::Mutex<ProcessResidency>>, Vec<u32>) {
        let (ws, page_ids) = filled_kv(&mut stores.kv.lock(), n_pages);
        let mut res = ProcessResidency::default();
        res.kv_working_sets
            .insert((model, engine, ws), KvSuspendHandle::detached());
        let res = Arc::new(std::sync::Mutex::new(res));
        register_residency(pid, Arc::downgrade(&res));
        planner.register_with_seq(pid, seq);
        planner.note_admitted(pid);
        (res, page_ids)
    };

    let pid_older = ProcessId::from_u128(1001);
    let pid_newer = ProcessId::from_u128(1002);
    let (_hold_old, _old_pages) = alloc_proc(pid_older, 1, 2);
    let (_hold_new, new_pages) = alloc_proc(pid_newer, 2, 4);

    type PreemptedLog = Arc<std::sync::Mutex<Vec<ProcessId>>>;
    let preempted: PreemptedLog = Arc::new(std::sync::Mutex::new(Vec::new()));
    let seen = Arc::clone(&preempted);
    let p_cb = Arc::clone(&planner);
    tracker.set_debt_handler(Arc::new(move |debt, _update| {
        let victims = p_cb.preempt_for_pin_debt(debt);
        seen.lock().unwrap().extend(victims);
    }));

    // Active-pin debt: pinned=6 > target=2 -> debt=4 pages -> must preempt pid_newer (4 pages)
    // and, its eviction run, enqueue UnpinPages { mode: Preserve } for all 4 of its KV pages.
    let update = ::engine::CapacityUpdate {
        target_capacity_pages: 2,
        pinned_pages: 6,
        max_fire_tokens: 64,
        pressure: 0.95,
        host_room: None,
    };
    tracker.on_capacity(::engine::CapacityUpdate {
        target_capacity_pages: 0,
        ..update
    });
    assert!(planner.is_resident(pid_older) && planner.is_resident(pid_newer));
    tracker.on_capacity(update);

    assert_eq!(tracker.active_pin_debt(), 4);
    let picked = preempted.lock().unwrap().clone();
    assert_eq!(
        picked,
        vec![pid_newer],
        "Worker PLEX must preempt lower-priority (newer) process before older process, \
         exactly one victim covering debt=4"
    );
    // The eviction runs as a task: fenced, its fires (none) waited for,
    // then its pages unpinned.
    for _ in 0..64 {
        if tracker.unpin_preserve_count() != 0 {
            break;
        }
        tokio::task::yield_now().await;
    }
    assert_eq!(
        tracker.unpin_preserve_count(),
        new_pages.len() as u64,
        "Worker PLEX preemption must queue UnpinPages(Preserve) for all 4 victim pages"
    );

    unregister_residency(pid_older);
    unregister_residency(pid_newer);
}
