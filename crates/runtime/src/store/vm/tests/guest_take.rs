use super::*;
use crate::planner::{PoolPort, RegistryPool};
use crate::store::registry;
use std::time::{Duration, Instant};

#[test]
fn a_page_reservation_takes_the_gate_before_the_store() {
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
    RegistryPool::new(model, engine_idx, false).release_device(pages);
    unregister_tracker(engine_idx);
}
