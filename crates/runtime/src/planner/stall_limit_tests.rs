use super::*;
use crate::planner::proc::Residency::Restoring;
use crate::scheduler::worker::test_lane::TestLane;

/// A budget of five chunks, four held by a saved chat.
fn saved_chat_budget() -> (Arc<ResidencyPlanner>, ProcessId, impl Sized) {
    let tracker = Arc::new(VmTracker::new(64));
    let model = budgeted_model(&tracker, None);
    let pool = RegistryPool::new(model, 0, false);
    let planner = Arc::new(ResidencyPlanner::new(Arc::new(pool)));
    tracker.on_capacity(stated(5));
    let (holder, saved) = kv_holder(&planner, model, u64::from(4 * LIST));
    planner.register_holder(holder, None);
    (planner, holder, (tracker, saved))
}

fn advance(seconds: u64) {
    test_clock::advance(std::time::Duration::from_secs(seconds));
}

/// Lets the drain task run, answers the lane's memory read, and lets it run again.
async fn read(lane: &mut TestLane, ask: &mut Ask<'_>) -> Option<Result<Acquired, PlannerError>> {
    let limit = std::time::Duration::from_millis(350);
    assert!(tokio::time::timeout(limit, ask.as_mut()).await.is_err());
    lane.take(&mut |_| Ok(()));
    tokio::time::timeout(limit, ask.as_mut()).await.ok()
}

fn starved(ended: Option<Result<Acquired, PlannerError>>) -> bool {
    matches!(ended, Some(Err(PlannerError::Starved { .. })))
}

#[tokio::test(flavor = "current_thread")]
async fn a_request_ends_after_twenty_quiet_seconds_and_its_program_keeps_its_work() {
    use crate::inferlet::process::{self as process_service, probe};
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let mut lane = TestLane::install(0);
    let (planner, holder, _budget) = saved_chat_budget();
    let (chat, _chat) = kv_holder(&planner, planner.locus().0, u64::from(LIST));
    let (pid, _request) = process(&planner);
    let (next, _next) = process(&planner);
    let seen = probe::spawn(pid);
    planner.arm_drain_task();
    test_clock::start();
    let mut waiting = ask(&planner, pid, one_record());
    let mut second = ask(&planner, next, one_record());
    assert!(read(&mut lane, &mut waiting).await.is_none());
    lane.device_busy = true;
    advance(20);
    // The device has work, then a program builds, then one just finished.
    assert!(read(&mut lane, &mut waiting).await.is_none());
    lane.device_busy = false;
    let (finish, built) = tokio::sync::oneshot::channel();
    let handle = crate::scheduler::scheduler_handle(0).unwrap();
    let mut build =
        Box::pin(handle.program_id_with(pid, Default::default(), |_, _| async { built.await? }));
    assert!(futures::poll!(&mut build).is_pending());
    assert!(read(&mut lane, &mut waiting).await.is_none());
    finish.send(Ok(::engine::ProgramId(3))).unwrap();
    assert!(build.await.is_ok());
    advance(19);
    assert!(read(&mut lane, &mut waiting).await.is_none());
    // A fire that lands gives 20 more seconds.
    drop(planner.fire_in_flight(chat));
    advance(19);
    assert!(read(&mut lane, &mut waiting).await.is_none());
    // So does a chat copied back, once until it runs a step.
    let restored = || {
        planner.with_inner(|inner| inner.procs.get_mut(&chat).unwrap().state = Restoring);
        planner.report_restored(chat);
    };
    restored();
    advance(19);
    assert!(read(&mut lane, &mut waiting).await.is_none());
    restored();
    advance(1);
    assert!(starved(read(&mut lane, &mut waiting).await));
    // Its program goes on; the next request gets 20 seconds at the front.
    advance(19);
    assert!(read(&mut lane, &mut second).await.is_none());
    advance(1);
    let ended = read(&mut lane, &mut second).await;
    test_clock::stop();
    assert!(starved(ended));
    // Every tier full: a chat ends, never the saved one.
    assert!(planner.fail_tiers_full(None));
    let saved_ends = planner.with_inner(|inner| inner.killing.contains(&holder));
    assert!(!saved_ends);
    process_service::terminate(pid, Ok("beams so far".into()));
    assert!(
        matches!(seen.await, Ok(probe::Seen::Terminate(Ok(ref out))) if out == "beams so far"),
        "the program, not the planner, ends the process"
    );
}
