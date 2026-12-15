use std::sync::{Arc, Mutex};

use super::{Demand, PoolPort, ProcessId, RegistryPool, ResidencyPlanner};
use crate::store::registry::{EngineStores, get, register_model_with_chunks};
use crate::store::rs::{RsGeometry, RsUnits};
use crate::store::shared::{SharedPool, tests::fixed_facts};

#[tokio::test]
async fn snapshot_asks_for_a_shared_chunk_when_its_state_and_buffer_compete() {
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
    let working_set = {
        let mut rs = stores.rs.lock().unwrap();
        let working_set = rs.create_working_set(RsGeometry {
            state_size: 1024,
            buffer_page_tokens: 4,
        });
        let prepared = rs
            .prepare_group(working_set, true, false, None, None, None)
            .unwrap();
        let epoch = rs.publish_prepared(prepared).unwrap();
        rs.settle(epoch);
        working_set
    };
    let pool = Arc::new(RegistryPool::new(model, 0, false));
    let free_chunks = shared.lock().unwrap().pool().free_chunks();
    let held = pool
        .reserve_device(pool.chunks_as_pages(free_chunks - 1))
        .unwrap();
    let rs = RsUnits {
        slots: 1,
        pages: 1,
        wbuf: 0,
    };
    assert!(pool.rs_stats().0.covers(rs));
    assert!(pool.reserve_rs(rs).is_none());
    let demand = Demand { kv_pages: 0, rs };
    let planner = Arc::new(ResidencyPlanner::new(pool.clone()));
    assert!(
        planner
            .acquire_snapshot(ProcessId::new_v4(), demand)
            .await
            .is_none()
    );

    {
        let mut rs = stores.rs.lock().unwrap();
        assert!(rs.checkpoint(working_set, [9; 32], None).unwrap());
        rs.release_working_set(working_set);
        rs.retire_idle();
    }
    planner.re_arm_idle_reclaim();
    assert!(pool.reserve_rs(rs).is_none());
    let grant = planner.acquire_snapshot(ProcessId::new_v4(), demand).await;
    assert!(
        grant.is_some(),
        "the idle checkpoint makes the combined take fit"
    );
    drop(grant);
    pool.release_device(held);
}
