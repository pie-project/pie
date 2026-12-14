use super::*;
use crate::store::{registry, rs::RsGeometry, shared, vm::VmTracker};

#[tokio::test(flavor = "current_thread")]
async fn a_mixed_shortage_can_park_kv_when_host_state_is_full() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let pool = Arc::new(std::sync::Mutex::new(shared::tests::pool()));
    let chunk = pool.lock().unwrap().list().unwrap().slots_per_chunk;
    let model = registry::register_model_with_chunks(
        16,
        &[registry::EngineStores {
            shared: Some(pool.clone()),
            ..Default::default()
        }],
    );
    let vm = Arc::new(VmTracker::default());
    let stores = registry::get(model, 0);
    let port = Arc::new(RegistryPool::new(model, 0, true).with_vm_swap_pages(2));
    let planner = Arc::new(ResidencyPlanner::new(port));
    assert!(planner.absorb_free(chunk));
    let holder = leaving(&planner, model, false);
    let mut rs = stores.rs.lock().unwrap();
    rs.attach_vm_tracker(vm.clone());
    let ws = rs.create_working_set(RsGeometry {
        state_size: 64,
        buffer_page_tokens: 4,
    });
    let record = rs.prepare_group(ws, true, false, None, None, None).unwrap();
    let record = rs.publish_prepared(record).unwrap();
    rs.settle(record);
    drop(rs);
    holder
        .residency
        .lock()
        .unwrap()
        .rs_working_sets
        .insert((model, 0, ws));
    let used = pool.lock().unwrap().used_state_chunks();
    vm.on_capacity(::engine::CapacityUpdate {
        target_capacity_pages: used * chunk,
        ..Default::default()
    });

    let head = ProcessId::new_v4();
    planner.register(head);
    planner.note_admitted(head);
    planner.with_inner(|inner| {
        inner.procs.get_mut(&holder.pid).unwrap().idle = true;
        inner.enqueue(
            head,
            allocation(Demand {
                kv_pages: chunk,
                rs: RsUnits::of(1, 0),
            }),
        );
    });
    planner.plan_eviction();
    let evicting = planner.with_inner(|inner| inner.evicting.contains_key(&holder.pid));
    crate::inferlet::process::residency::unregister_residency(holder.pid);
    drop(holder);
    drop(planner);
    assert!(
        evicting,
        "the resident's KV can swap even when its record stays put"
    );
}
