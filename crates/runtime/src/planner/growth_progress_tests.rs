use super::*;
use crate::governor::PoolTarget;
use crate::planner::global::set_test_planner;
use crate::store::registry::{self, EngineStores, register_model_with_chunks};
use crate::store::shared::{SharedGrow, Tiers, tests::grow_pool};

#[tokio::test(flavor = "current_thread")]
async fn a_target_rise_with_no_swap_room_serves_the_waiting_pages() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let shared = Arc::new(std::sync::Mutex::new(grow_pool(false, false)));
    register_model_with_chunks(16, &[]);
    let model = register_model_with_chunks(
        16,
        &[EngineStores {
            shared: Some(shared.clone()),
            max_context: 256,
            tiers: Tiers {
                disk_slots: 1,
                disk_chunk_slots: 1,
                ..Tiers::default()
            },
            ..EngineStores::default()
        }],
    );
    let mut grow = SharedGrow::new(model, 0, shared).with_lane(|_| Ok(()));
    let port = Arc::new(RegistryPool::new(model, 0, true).with_shared_grow(grow.clone()));
    let held = port.reserve_device_up_to(u32::MAX);
    let stores = registry::get(model, 0);
    let disk = stores.kv.lock().take_disk_chunks(1, 1).unwrap();
    let planner = Arc::new(ResidencyPlanner::new(port.clone()));
    planner.returns.drain.get_or_init(Default::default);
    let pid = ProcessId::new_v4();
    planner.register(pid);
    planner.note_admitted(pid);
    planner.with_inner(|inner| inner.procs.get_mut(&pid).unwrap().seated = true);
    let demand = Demand {
        kv_pages: 1,
        ..Demand::default()
    };
    let mut request = Box::pin(planner.acquire(pid, pid, demand));
    assert!(futures::poll!(&mut request).is_pending());
    assert_eq!(planner.swap_stats(), (0, 1));

    // Place the raise between the first grow check and eviction's decision.
    assert!(!port.grow(demand));
    let _ = grow.retarget(u64::from(u32::MAX));
    let promised = planner.plan_eviction(false);
    assert_eq!(planner.stats.starvations.load(Ordering::Relaxed), 0);
    assert!(promised);

    set_test_planner(model, 0, Some(planner.clone()));
    grow.walk().await;
    set_test_planner(model, 0, None);
    planner.plan();
    assert!(matches!(
        futures::poll!(&mut request),
        std::task::Poll::Ready(Ok(Acquired::Granted(_)))
    ));
    port.release_device(held);
    stores.kv.lock().give_disk_chunks(&disk, 1);
}
