use std::time::Duration;

use super::*;
use crate::pipeline::fire::rs::{prepare, settle};
use crate::rt::test_clock;
use crate::scheduler::worker::test_lane::TestLane;
use crate::store::rs::RsGeometry;

#[tokio::test(flavor = "current_thread")]
async fn pin_debt_victim_resumes_after_eight_seconds_without_room() {
    let outcome = wait_for_paused_reply(true).await;
    assert!(matches!(outcome, Some(Ok(()))), "{outcome:?}");
}

#[tokio::test(flavor = "current_thread")]
async fn pin_debt_victim_ends_at_twenty_seconds_without_room() {
    let outcome = wait_for_paused_reply(false).await;
    assert!(
        matches!(outcome, Some(Err(PlannerError::Starved { .. }))),
        "{outcome:?}"
    );
}

async fn wait_for_paused_reply(returns: bool) -> Option<Result<(), PlannerError>> {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let tracker = Arc::new(VmTracker::new(64));
    let model = budgeted_model(&tracker, None);
    tracker.on_capacity(stated(8));
    let port = Arc::new(RegistryPool::new(model, 0, true).with_vm_swap_pages(4096));
    let planner = Arc::new(ResidencyPlanner::new(port.clone()));
    let (pid, residency) = kv_holder(&planner, model, u64::from(2 * LIST));
    let state = {
        let stores = get(model, 0);
        let mut rs = stores.rs.lock().unwrap();
        let ws = rs.create_working_set(RsGeometry {
            state_size: 1024,
            buffer_page_tokens: 16,
        });
        let first = prepare(&mut rs, ws, 1).unwrap();
        settle(&mut rs, first.txn);
        ws
    };
    residency
        .lock()
        .unwrap()
        .rs_working_sets
        .insert((model, 0, state));

    let mut lane = TestLane::install(0);
    planner.arm_drain_task();
    tracker.set_debt_handler(planner.pin_debt_handler());
    test_clock::start();
    tracker.on_capacity(::engine::CapacityUpdate {
        target_capacity_pages: 1,
        pinned_pages: 2 * LIST,
        ..stated(0)
    });
    assert!(!planner.is_resident(pid));
    assert_eq!(port.free_chunks(), 0);
    assert_eq!(port.rs_stats().0.slots, 0);
    let mut restore = std::pin::pin!(planner.wait_resident(pid));
    for _ in 0..PASSES {
        lane.take(&mut |_| Ok(()));
        tokio::task::yield_now().await;
        planner.tick();
    }
    test_clock::advance(Duration::from_secs(if returns { 8 } else { 19 }));
    planner.tick();
    let early = restore.as_mut().now_or_never();
    if early.is_none() {
        if returns {
            tracker.on_capacity(stated(8));
        } else {
            test_clock::advance(Duration::from_secs(1));
        }
        for _ in 0..PASSES {
            lane.take(&mut |_| Ok(()));
            tokio::task::yield_now().await;
            if !returns {
                planner.tick();
            }
        }
    }
    test_clock::stop();
    assert!(early.is_none(), "the paused reply ended early: {early:?}");
    restore.now_or_never()
}
