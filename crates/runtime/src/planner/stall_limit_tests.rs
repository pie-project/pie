use super::*;
use crate::planner::proc::Residency;
use crate::scheduler::worker::test_lane::TestLane;
use std::time::Duration;

const WAKE_LIMIT: Duration = Duration::from_millis(350);

struct SavedChatBudget {
    planner: Arc<ResidencyPlanner>,
    tracker: Arc<VmTracker>,
    holder: ProcessId,
    _saved: Arc<Mutex<ProcessResidency>>,
}

fn saved_chat_budget(chunks: u32) -> SavedChatBudget {
    let tracker = Arc::new(VmTracker::new(64));
    let model = budgeted_model(&tracker, None);
    let planner = Arc::new(ResidencyPlanner::new(Arc::new(RegistryPool::new(
        model, 0, false,
    ))));
    tracker.on_capacity(stated(chunks));
    let (holder, saved) = kv_holder(&planner, model, u64::from((chunks - 1) * LIST));
    planner.register_holder(holder, None);
    SavedChatBudget {
        planner,
        tracker,
        holder,
        _saved: saved,
    }
}

fn advance(seconds: u64) {
    test_clock::advance(Duration::from_secs(seconds));
}

#[tokio::test(flavor = "current_thread")]
async fn only_the_first_successful_restore_without_a_fire_restarts_the_wait() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    for (repeat, failed) in [(false, false), (true, false), (false, true)] {
        let SavedChatBudget {
            planner, _saved, ..
        } = saved_chat_budget(5);
        let (neighbour, _neighbour) = kv_holder(&planner, planner.locus().0, u64::from(LIST));
        let (pid, _request) = process(&planner);
        let start_restore = || {
            planner.with_inner(|inner| {
                inner.procs.get_mut(&neighbour).unwrap().state = Residency::Restoring;
            });
        };
        planner.arm_drain_task();
        test_clock::start();
        let mut waiting = ask(&planner, pid, one_record());
        let before_copy = tokio::time::timeout(WAKE_LIMIT, waiting.as_mut()).await;
        assert!(before_copy.is_err());
        start_restore();
        advance(21);
        let during = tokio::time::timeout(WAKE_LIMIT, waiting.as_mut()).await;
        assert!(during.is_err(), "the copy is still in progress");
        if failed {
            planner.restore_failed(neighbour, "test copy failure");
        } else {
            planner.report_restored(neighbour);
            assert!(planner.with_inner(|inner| inner.runnable()));
            advance(19);
            let before_deadline = tokio::time::timeout(WAKE_LIMIT, waiting.as_mut()).await;
            assert!(
                before_deadline.is_err(),
                "the first copy back gives a fresh 20 seconds"
            );
            if repeat {
                start_restore();
                planner.report_restored(neighbour);
            }
            advance(1);
        }
        let ended = tokio::time::timeout(WAKE_LIMIT, waiting.as_mut()).await;
        test_clock::stop();
        assert!(
            matches!(ended, Ok(Err(PlannerError::Starved { .. }))),
            "request did not end by name: repeat={repeat}, failed={failed}"
        );
    }
}

#[tokio::test(flavor = "current_thread")]
async fn the_next_request_gets_twenty_seconds_at_the_front() {
    head_changes(true).await;
}

#[tokio::test(flavor = "current_thread")]
async fn another_allocation_at_the_front_restarts_the_wait() {
    head_changes(false).await;
}

async fn head_changes(restore: bool) {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let SavedChatBudget {
        planner,
        holder,
        _saved,
        ..
    } = saved_chat_budget(5);
    let (restoring, _restoring) = process(&planner);
    planner.set_idle(restoring, true);
    let (first, _first) = process(&planner);
    let (next, _next) = process(&planner);
    planner.arm_drain_task();
    test_clock::start();
    let first_ask = ask(&planner, first, one_record());
    let mut waiting = ask(&planner, next, one_record());
    assert_eq!(
        planner.with_inner(|inner| inner.unmet_head().unwrap().1.pid),
        first
    );
    advance(25);
    drop(first_ask);
    planner.unregister(first);
    let on_reaching_front = tokio::time::timeout(WAKE_LIMIT, waiting.as_mut()).await;
    assert!(
        on_reaching_front.is_err(),
        "the earlier wait must not expire this head"
    );
    advance(19);
    assert!(
        tokio::time::timeout(WAKE_LIMIT, waiting.as_mut())
            .await
            .is_err()
    );
    if restore {
        planner.with_inner(|inner| {
            use crate::planner::{proc::Residency, wait::WaitKind};
            inner.procs.get_mut(&restoring).unwrap().state = Residency::Evicted;
            let kind = WaitKind::Restore {
                demand: one_record(),
            };
            let key = inner.enqueue(restoring, kind);
            assert_eq!(inner.unmet_head().unwrap().1.pid, restoring);
            inner.queue.remove(&key);
            inner.procs.get_mut(&restoring).unwrap().state = Residency::Resident;
        });
    } else {
        planner.set_idle(restoring, false);
        let turns_first = ask(&planner, restoring, one_record());
        assert_eq!(
            planner.with_inner(|inner| inner.unmet_head().unwrap().1.pid),
            restoring
        );
        drop(turns_first);
        planner.set_idle(restoring, true);
    }
    assert_eq!(
        planner.with_inner(|inner| inner.unmet_head().unwrap().1.pid),
        next
    );
    advance(1);
    if !restore {
        assert!(
            tokio::time::timeout(WAKE_LIMIT, waiting.as_mut())
                .await
                .is_err()
        );
        advance(19);
    }
    let ended = tokio::time::timeout(WAKE_LIMIT, waiting.as_mut()).await;
    test_clock::stop();
    assert!(matches!(ended, Ok(Err(PlannerError::Starved { .. }))));
    assert_eq!(planner.holder_resident(holder), Some(true));
}

#[tokio::test(flavor = "current_thread")]
async fn a_lowered_vm_budget_waits_until_the_deadline_or_a_rise() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    for raise in [true, false] {
        let SavedChatBudget {
            planner,
            tracker,
            _saved,
            ..
        } = saved_chat_budget(7);
        assert_eq!(planner.port.held_back(), 0);
        let (pid, _request) = process(&planner);
        test_clock::start();
        let mut waiting = ask(&planner, pid, one_record());
        tracker.on_capacity(stated(5));
        advance(19);
        assert!(beat(&planner, &mut waiting, PASSES).await.is_none());
        if raise {
            tracker.on_capacity(stated(9));
        } else {
            advance(1);
        }
        let result = beat(&planner, &mut waiting, PASSES).await;
        test_clock::stop();
        if raise {
            assert!(matches!(result, Some(Ok(Acquired::Granted(_)))));
        } else {
            assert!(matches!(result, Some(Err(PlannerError::Starved { .. }))));
        }
    }
}

#[tokio::test(flavor = "current_thread")]
async fn the_deadline_waits_for_the_lane_and_for_submitted_work() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let failed = Err(anyhow::anyhow!("build failed"));
    for (seconds, memory_read, inline_work, build) in [
        (35, Some(true), false, None),
        (60, Some(false), true, None),
        (20, Some(false), false, None),
        (20, None, false, None),
        (35, Some(false), false, Some(Ok(::engine::ProgramId(3)))),
        (35, Some(false), false, Some(failed)),
    ] {
        let mut lane = TestLane::install(0);
        lane.memory_read = memory_read;
        let SavedChatBudget {
            planner,
            tracker,
            _saved,
            ..
        } = saved_chat_budget(5);
        let (neighbour, _neighbour) = kv_holder(&planner, planner.locus().0, u64::from(LIST));
        let (pid, _request) = process(&planner);
        planner.arm_drain_task();
        test_clock::start();
        let (finish, built) = tokio::sync::oneshot::channel();
        let handle = crate::scheduler::scheduler_handle(0).unwrap();
        let mut registration = Box::pin(handle.program_id_with(
            neighbour,
            Default::default(),
            |_, _| async { built.await? },
        ));
        if build.is_some() {
            assert!(futures::poll!(&mut registration).is_pending());
        }
        let fire = build.is_none().then(|| planner.fire_in_flight(neighbour));
        let mut waiting = ask(&planner, pid, one_record());
        assert!(
            tokio::time::timeout(WAKE_LIMIT, waiting.as_mut())
                .await
                .is_err()
        );
        assert!(planner.with_inner(|inner| inner.runnable()));
        advance(seconds);
        let before_answer = tokio::time::timeout(WAKE_LIMIT, waiting.as_mut()).await;
        assert!(
            before_answer.is_err(),
            "must get a fresh answer before ending the head"
        );
        if !inline_work {
            lane.take(&mut |_| Ok(()));
            assert!(
                lane.memory_reads > 0,
                "the drain task asked without an outside event"
            );
        }
        let mut first_answer = tokio::time::timeout(WAKE_LIMIT, waiting.as_mut()).await;
        let mut built_program = false;
        if let Some(outcome) = build {
            assert!(first_answer.is_err(), "build still running");
            built_program = outcome.is_ok();
            finish.send(outcome).unwrap();
            assert_eq!(registration.await.is_ok(), built_program);
            advance(19);
            assert!(beat(&planner, &mut waiting, PASSES).await.is_none());
            lane.take(&mut |_| Ok(()));
            assert!(beat(&planner, &mut waiting, PASSES).await.is_none());
            if !built_program {
                advance(1);
                assert!(beat(&planner, &mut waiting, PASSES).await.is_none());
                lane.take(&mut |_| Ok(()));
                first_answer = tokio::time::timeout(WAKE_LIMIT, waiting.as_mut()).await;
            }
        }
        if memory_read == Some(true) || inline_work || built_program {
            assert!(
                first_answer.is_err(),
                "the lane or its device is still busy"
            );
            lane.memory_read = Some(false);
            drop(fire);
            tracker.on_capacity(stated(7));
            lane.take(&mut |_| Ok(()));
            let served = tokio::time::timeout(WAKE_LIMIT, waiting.as_mut()).await;
            assert!(matches!(served, Ok(Ok(Acquired::Granted(_)))));
        } else {
            assert!(matches!(
                first_answer,
                Ok(Err(PlannerError::Starved { .. }))
            ));
        }
        test_clock::stop();
    }
}

#[tokio::test(flavor = "current_thread")]
async fn a_saved_chat_stays_after_its_disk_copy_fails() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let model = crate::store::registry::register_model_with_swap(16, &[2], &[0], &[2], &[], &[]);
    let planner = Arc::new(ResidencyPlanner::new(Arc::new(RegistryPool::new(
        model, 0, true,
    ))));
    let (holder, _saved) = kv_holder(&planner, model, 2);
    planner.register_holder(holder, None);
    let (pid, _request) = process(&planner);
    let mut lane = TestLane::install(0);
    planner.arm_drain_task();
    let disk = tempfile::tempdir().unwrap();
    let source = disk.path().join("saved-chat");
    std::fs::write(&source, b"saved chat").unwrap();
    test_clock::start();
    let mut waiting = ask(&planner, pid, pages(1));
    let ended = tokio::time::timeout(Duration::from_secs(2), async {
        let mut failed_copy = false;
        loop {
            for copy in lane.take(&mut |_| Ok(())) {
                assert!(copy.to_disk && !failed_copy, "one actual disk move");
                copy.fail_io(std::fs::copy(&source, disk.path()).unwrap_err());
                failed_copy = true;
                advance(20);
            }
            if let Some(ended) = beat(&planner, &mut waiting, 1).await {
                assert!(failed_copy, "ending must follow the copy failure");
                break ended;
            }
        }
    })
    .await;
    test_clock::stop();
    assert!(
        matches!(ended, Ok(Err(PlannerError::Starved { .. }))),
        "{:?}",
        ended.as_ref().ok().map(said)
    );
    assert_eq!(planner.holder_resident(holder), Some(true));
    assert_eq!(
        planner
            .stats
            .eviction_faults
            .load(std::sync::atomic::Ordering::Relaxed),
        1
    );
}

#[tokio::test(flavor = "current_thread")]
async fn an_expired_ask_lets_its_program_return_what_it_has() {
    use crate::inferlet::process::{self as process_service, probe};
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let SavedChatBudget {
        planner,
        tracker,
        _saved,
        ..
    } = saved_chat_budget(7);
    let (pid, _request) = process(&planner);
    let seen = probe::spawn(pid);
    test_clock::start();
    let mut waiting = ask(&planner, pid, one_record());
    tracker.on_capacity(stated(5));
    advance(20);
    let refused = beat(&planner, &mut waiting, PASSES).await;
    test_clock::stop();
    assert!(matches!(refused, Some(Err(PlannerError::Starved { .. }))));
    process_service::terminate(pid, Ok("beams so far".into()));
    assert!(
        matches!(seen.await, Ok(probe::Seen::Terminate(Ok(ref out))) if out == "beams so far"),
        "the program, not the planner, ends the process"
    );
}
