use super::*;

#[tokio::test(flavor = "current_thread")]
async fn a_deadline_ends_the_head_beside_a_saved_chat() {
    use std::sync::atomic::Ordering;
    use std::time::Duration;

    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let tracker = Arc::new(VmTracker::new(64));
    let model = budgeted_model(&tracker, None);
    let planner = Arc::new(ResidencyPlanner::new(Arc::new(RegistryPool::new(
        model, 0, false,
    ))));
    let mut lane = crate::scheduler::worker::test_lane::TestLane::install(0);
    let newcomer = ProcessId::new_v4();
    planner.register(newcomer);
    tracker.on_capacity(stated(0));
    let try_admit = || planner.acquire(newcomer, newcomer, pages(1));
    let refused = |result| matches!(result, Err(PlannerError::AdmissionRefused { .. }));
    assert!(refused(try_admit().await));
    tokio::task::yield_now().await;
    assert!(refused(try_admit().await));
    tokio::task::yield_now().await;
    tracker.on_capacity(stated(5));
    lane.take(&mut |_| Ok(()));
    assert_eq!(lane.memory_reads, 1, "both refusals share one read");
    assert!(matches!(try_admit().await, Ok(Acquired::Granted(_))));
    planner.unregister(newcomer);
    tokio::task::yield_now().await;

    tracker.on_capacity(stated(8));
    let (holder, _saved) = kv_holder(&planner, model, u64::from(4 * LIST));
    planner.register_holder(holder, None);
    let (pid, _residency) = process(&planner);
    let (other, _other_residency) = process(&planner);
    let fire = planner.fire_in_flight(other);
    planner.arm_drain_task();
    test_clock::start();
    tracker.on_capacity(stated(5));
    assert!(planner.port.device_stats().1 < 6 * LIST);
    let mut waiting = ask(&planner, pid, pages(6 * LIST));
    test_clock::advance(Duration::from_secs(5));
    assert!(beat(&planner, &mut waiting, PASSES).await.is_none());
    lane.take(&mut |_| Ok(()));
    assert_eq!(lane.memory_reads, 1, "a fire can sample the budget");
    drop(fire);
    planner.unregister(other);
    assert!(beat(&planner, &mut waiting, PASSES).await.is_none());
    lane.take(&mut |_| Ok(()));
    assert_eq!(lane.memory_reads, 2, "a stuck head asks for a read");
    let passes = planner.stats.plan_passes.load(Ordering::Relaxed);
    test_clock::advance(Duration::from_secs(19));
    assert!(beat(&planner, &mut waiting, PASSES).await.is_none());
    assert_eq!(
        planner.stats.plan_passes.load(Ordering::Relaxed),
        passes,
        "ticks that wake the over-budget waiter leave the planner settled"
    );
    test_clock::advance(Duration::from_secs(1));
    assert!(beat(&planner, &mut waiting, PASSES).await.is_none());
    lane.take(&mut |_| Ok(()));
    let mut ended = beat(&planner, &mut waiting, PASSES).await;
    if ended.is_none() {
        // A read queued before the deadline can finish first. Answer the
        // fresh read before expecting the stalled request to end.
        lane.take(&mut |_| Ok(()));
        ended = beat(&planner, &mut waiting, PASSES).await;
    }
    test_clock::stop();
    assert!(
        matches!(ended, Some(Err(PlannerError::Starved { .. }))),
        "expected a starved error after 20 seconds without progress, got {:?}",
        ended.as_ref().map(said)
    );
    assert!(lane.memory_reads >= 3, "the deadline asks for a fresh read");
    assert_eq!(planner.holder_resident(holder), Some(true));
}

#[tokio::test(flavor = "current_thread")]
async fn pin_debt_leaves_a_claimed_saved_chat_resident() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let tracker = Arc::new(VmTracker::new(64));
    let model = budgeted_model(&tracker, None);
    let planner = Arc::new(ResidencyPlanner::new(Arc::new(RegistryPool::new(
        model, 0, true,
    ))));
    let (holder, _saved) = kv_holder(&planner, model, u64::from(2 * LIST));
    planner.register_holder(holder, None);
    planner.claim_holder(holder);
    planner.wait_not_moving(holder).await;

    assert!(planner.preempt_for_pin_debt(LIST).is_empty());
    assert_eq!(planner.holder_resident(holder), Some(true));
}

#[tokio::test(flavor = "current_thread")]
async fn a_bind_refused_with_no_shard_room_waits_for_a_change() {
    check_bind_under_zero_budget(true).await;
}

#[tokio::test(flavor = "current_thread")]
async fn a_bind_ends_by_name_if_the_budget_stays_at_zero() {
    check_bind_under_zero_budget(false).await;
}

async fn check_bind_under_zero_budget(returns: bool) {
    use std::{cell::Cell, future::ready};

    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let tracker = Arc::new(VmTracker::new(64));
    let model = budgeted_model(&tracker, None);
    let planner = Arc::new(ResidencyPlanner::new(Arc::new(RegistryPool::new(
        model, 0, false,
    ))));
    let (pid, _residency) = process(&planner);
    planner.arm_drain_task();
    tracker.on_capacity(stated(0));
    let attempts = Cell::new(0);
    let mut bind = std::pin::pin!(crate::store::roles::bind_when_resident(
        pid,
        || {
            let attempt = attempts.get();
            attempts.set(attempt + 1);
            if attempt == 1 && !returns {
                tracker.on_capacity(stated(0));
            }
            ready(if attempt < 2 {
                Err(::engine::Error::GuestShort {
                    runs: Vec::new(),
                    singles: 2 + attempt,
                    free: 0,
                }
                .into())
            } else {
                Ok(())
            })
        },
        || ready(Ok::<(), String>(())),
        |_, _| ready(Ok(())),
        || None,
        |_, _, _| false,
        |_, _, _| ready(Ok(super::super::BindRoomWait::IdleOut)),
        |_, _, _| false,
        |run, pieces, singles| planner
            .wait_bind_room(pid, run, pieces, singles)
            .map(|result| result.map_err(|error| error.lead(error.to_string()))),
        || {},
        |waits| planner.set_bind_waiting(pid, waits),
        || ready(()),
    ));
    for _ in 0..PASSES {
        assert!(bind.as_mut().now_or_never().is_none());
        tokio::task::yield_now().await;
    }
    assert_eq!(attempts.get(), 1);
    tracker.on_capacity(stated(2));
    for _ in 0..PASSES {
        assert!(bind.as_mut().now_or_never().is_none());
        tokio::task::yield_now().await;
    }
    assert_eq!(attempts.get(), 2);
    test_clock::start();
    if returns {
        tracker.on_capacity(stated(5));
    } else {
        test_clock::advance(super::super::plan::STALL_LIMIT);
    }
    let outcome = tokio::time::timeout(std::time::Duration::from_secs(1), bind).await;
    test_clock::stop();
    let outcome = outcome.expect("bind ended");
    let starved = outcome.map_err(|error| format!("{error:#}").contains("[starved]"));
    assert_eq!(starved, if returns { Ok(()) } else { Err(true) });
}

#[tokio::test(flavor = "current_thread")]
async fn a_running_reply_uses_open_slots_under_a_small_target() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    for (target, held) in [(0, 1), (1, 1), (0, LIST), (1, LIST)] {
        let tracker = Arc::new(VmTracker::new(64));
        let model = budgeted_model(&tracker, None);
        let planner = Arc::new(ResidencyPlanner::new(Arc::new(RegistryPool::new(
            model, 0, false,
        ))));
        let (pid, _residency) = kv_holder(&planner, model, u64::from(held));
        let mut capacity = stated(0);
        capacity.target_capacity_pages = target;
        tracker.on_capacity(capacity);
        let mut next = std::pin::pin!(planner.acquire(pid, pid, pages(1)));
        if held == LIST {
            assert!(next.as_mut().now_or_never().is_none());
            tracker.on_capacity(stated(5));
        }
        let got = next.now_or_never().expect("the page is granted");
        assert!(matches!(got, Ok(Acquired::Granted(_))));
    }
}
