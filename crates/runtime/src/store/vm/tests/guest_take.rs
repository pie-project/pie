use super::*;
use crate::planner::{PoolPort, RegistryPool};
use crate::store::registry;
use std::sync::mpsc;
use std::time::{Duration, Instant};

#[test]
fn page_reservations_wait_outside_the_store_during_guest_bind() {
    let engine_idx = 7;
    let model = registry::register_model(16, &[16; 8], &[0; 8]);
    let store = registry::get(model, engine_idx).kv;
    let tracker = Arc::new(VmTracker::new(64));
    register_tracker(engine_idx, Arc::clone(&tracker));
    let mut held = store.lock();
    held.attach_vm_tracker(Arc::clone(&tracker));
    let allocation =
        std::thread::spawn(move || RegistryPool::new(model, engine_idx, false).reserve_device(1));
    let deadline = Instant::now() + Duration::from_secs(5);
    while tracker.take_gate.try_write().is_ok() {
        assert!(
            Instant::now() < deadline,
            "reservation waited for the store first"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
    drop(held);
    let pages = allocation.join().unwrap().unwrap();

    let (mut engine, _, _) = open_mock_vm_group(false);
    let (evicted, received) = mpsc::channel();
    engine.on_evicted(Arc::new(move |_, pages| {
        store.lock().on_vm_evicted_pages(&pages);
        evicted.send(pages).unwrap();
    }));
    engine.on_capacity(Arc::new(move |update| tracker.on_capacity(update)));
    let allocation = guest_take(engine_idx, &mut engine, |engine| {
        let allocation = std::thread::spawn(move || {
            RegistryPool::new(model, engine_idx, false).reserve_device(1)
        });
        engine.bind_instance(&Default::default()).unwrap();
        allocation
    });
    assert_eq!(received.try_recv().unwrap(), [5]);
    assert!(allocation.join().unwrap().is_none());
    RegistryPool::new(model, engine_idx, false).release_device(pages);
    unregister_tracker(engine_idx);
}
