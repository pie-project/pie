use super::budget_tests::{
    LIST, budgeted_model, kv_holder, one_record, process, said, settled_record, stated,
};
use super::{Acquired, PlannerError, PoolPort, RegistryPool, ResidencyPlanner, StarveCause};
use crate::scheduler::worker::test_lane::TestLane;
use crate::store::{registry::get, vm::VmTracker};
use futures::FutureExt;
use std::{sync::Arc, time::Duration};

#[tokio::test(flavor = "current_thread")]
async fn a_lone_waiter_after_a_capacity_increase_is_served() {
    lone_waiter(true, None).await;
    lone_waiter(false, Some(true)).await;
}

#[tokio::test(flavor = "current_thread")]
async fn a_lone_waiter_at_fixed_capacity_is_served_or_fails_by_name() {
    lone_waiter(false, None).await;
    lone_waiter(false, Some(false)).await;
}

async fn lone_waiter(raise_capacity: bool, read_succeeds: Option<bool>) {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let tracker = Arc::new(VmTracker::new(64));
    let model = budgeted_model(&tracker, Some(11)); // 11 new chunks beside the first slot.
    let port = Arc::new(RegistryPool::new(model, 0, true).with_vm_swap_pages(4096));
    tracker.on_capacity(stated(30));
    let planner = Arc::new(ResidencyPlanner::new(port.clone()));
    let (parent, parent_residency) = process(&planner);
    planner.register_holder(parent, None);
    let (child, child_residency) = kv_holder(&planner, model, u64::from(10 * LIST));
    let stores = get(model, 0);
    let (state, fork) = {
        let mut rs = stores.rs.lock().unwrap();
        let state = settled_record(&mut rs);
        let fork = rs.fork(state).unwrap();
        (state, fork)
    };
    for (residency, set) in [(&parent_residency, state), (&child_residency, fork)] {
        residency
            .lock()
            .unwrap()
            .rs_working_sets
            .insert((model, 0, set));
    }

    let mut demand = one_record();
    demand.kv_pages = LIST;
    let mut waiting = Box::pin(planner.acquire(child, child, demand));
    assert!(waiting.as_mut().now_or_never().is_none());
    assert_eq!(port.free_chunks(), 7);
    assert_eq!(port.rs_short_chunks(demand.rs), 4);
    planner.with_inner(|inner| {
        let (_, head) = inner.unmet_head().unwrap();
        assert_eq!(
            (inner.queue.len(), head.pid, inner.accum.len()),
            (1, child, LIST as usize)
        );
        assert!(inner.procs[&parent].idle && inner.nothing_in_flight());
    });
    assert!(planner.is_resident(parent));
    planner.arm_drain_task();
    if !raise_capacity && read_succeeds.is_none() {
        planner.with_inner(|inner| inner.stall_forced = None);
        planner.tick();
        assert!(waiting.as_mut().now_or_never().is_none());
    }
    if raise_capacity {
        tracker.on_capacity(stated(34)); // Inject the reading; this fixture has no shard.
    }
    let mut lane = read_succeeds.map(|_| TestLane::install(0));
    if let Some((succeeds, lane)) = read_succeeds.zip(lane.as_mut()) {
        let answer = tokio::time::timeout(Duration::from_secs(1), lane.memory_read())
            .await
            .expect("the stalled planner asks the engine lane to read");
        planner.tick();
        assert!(waiting.as_mut().now_or_never().is_none());
        if succeeds {
            tracker.on_capacity(stated(34));
        }
        let read = succeeds
            .then_some(())
            .ok_or_else(|| anyhow::anyhow!("read failed"));
        answer.send(read).unwrap();
    }
    let result = tokio::time::timeout(Duration::from_secs(2), waiting)
        .await
        .expect("timed out after 2s from ShortRs (kv_missing=0, nothing in flight)");
    assert!(
        match result {
            Ok(Acquired::Granted(_)) => raise_capacity || read_succeeds == Some(true),
            Err(PlannerError::Starved {
                cause: StarveCause::SoleHolder,
                ..
            }) => !raise_capacity && read_succeeds != Some(true),
            _ => false,
        },
        "unexpected result: {}",
        said(&result)
    );
    assert!(
        lane.is_none_or(|mut lane| lane.memory_read().now_or_never().is_none()),
        "one read per request"
    );
    assert!(planner.is_resident(parent));
}
