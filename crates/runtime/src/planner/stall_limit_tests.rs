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
    lane.take();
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

/// The room a request asks is a finished chat's cache, let go behind a fire.
/// While that runs, or the device does, the request waits however long, and is
/// served as it lands. A fire that never lands, with nothing else to wait
/// for, ends the request at its limit, at once and not by turning on the spot.
#[tokio::test(flavor = "current_thread")]
async fn pages_behind_a_fire_are_waited_for_while_it_runs_and_no_longer() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    for lands in [true, false] {
        let mut lane = TestLane::install(0);
        let (planner, _holder, _budget) = saved_chat_budget();
        let stores = get(planner.locus().0, 0);
        let kv = &stores.kv;
        let epoch = crate::store::registry::with_kv_lock(kv, "test", |kv| {
            let ws = idle_cache_tests::shared_set(kv, 77, LIST);
            let epoch = kv.begin_fire();
            kv.release_working_set(ws, epoch);
            epoch
        });
        let (reader, _reader) = process(&planner);
        let (pid, _request) = process(&planner);
        planner.arm_drain_task();
        test_clock::start();
        let runs = planner.fire_in_flight(reader);
        let mut waiting = ask(&planner, pid, pages(LIST / 2));
        lane.device_busy = true;
        for _ in 0..5 {
            assert!(read(&mut lane, &mut waiting).await.is_none());
            advance(19);
        }
        if lands {
            let settle = |kv: &mut crate::store::kv::KvStore| kv.settle(epoch);
            crate::store::registry::with_kv_lock(kv, "test", settle);
            drop(runs);
            planner.pages_freed();
            let limit = std::time::Duration::from_secs(5);
            let served = tokio::time::timeout(limit, waiting.as_mut()).await;
            assert!(matches!(served, Ok(Ok(_))), "served as it lands");
            test_clock::stop();
            continue;
        }
        // Its process is told it landed; its place in the order stays open.
        drop(runs);
        lane.device_busy = false;
        assert!(read(&mut lane, &mut waiting).await.is_none());
        advance(20);
        let before = planner
            .stats
            .plan_passes
            .load(std::sync::atomic::Ordering::Relaxed);
        planner.poke();
        let ended = read(&mut lane, &mut waiting).await;
        test_clock::stop();
        assert!(starved(ended));
        let passes = planner
            .stats
            .plan_passes
            .load(std::sync::atomic::Ordering::Relaxed);
        assert!(passes - before < 50, "{} passes", passes - before);
    }
}

/// A lone chat asks for the room of cache let go behind a fire that landed,
/// whose settle is still queued on the settle thread: with nothing in flight
/// it waits for that queue, however often it is looked at, and is served.
#[tokio::test(flavor = "current_thread")]
async fn a_lone_chat_waits_for_a_settle_still_queued() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let mut lane = TestLane::install(0);
    let tracker = Arc::new(VmTracker::new(64));
    let model = budgeted_model(&tracker, None);
    let pool = RegistryPool::new(model, 0, false);
    let planner = Arc::new(ResidencyPlanner::new(Arc::new(pool)));
    tracker.on_capacity(stated(5));
    let (chat, _held) = kv_holder(&planner, model, u64::from(4 * LIST));
    let with_kv = move |f: &mut dyn FnMut(&mut crate::store::kv::KvStore)| {
        crate::store::registry::with_kv_lock(&get(model, 0).kv, "test", |kv| f(kv));
    };
    let mut epoch = 0;
    with_kv(&mut |kv| {
        let ws = idle_cache_tests::shared_set(kv, 78, LIST);
        epoch = kv.begin_fire();
        kv.release_working_set(ws, epoch);
    });
    // The lane resolved the fire: its settle is the settle thread's to run.
    let (run, runs) = std::sync::mpsc::channel::<()>();
    let settles = Arc::clone(&planner);
    let queue = move || {
        crate::scheduler::lane::mark_engine_lane();
        crate::pipeline::fire::settled_off_lane(move || {
            let _ = runs.recv();
            with_kv(&mut |kv| kv.settle(epoch));
            settles.pages_freed();
        });
    };
    std::thread::spawn(queue).join().expect("queued");
    planner.arm_drain_task();
    test_clock::start();
    let mut waiting = ask(&planner, chat, pages(LIST / 2));
    for seconds in [0, 1, 18] {
        advance(seconds);
        planner.poke();
        assert!(read(&mut lane, &mut waiting).await.is_none(), "it waits");
    }
    assert!(planner.alone_on_device(chat), "it holds the pool alone");
    run.send(()).expect("the settle thread");
    let limit = std::time::Duration::from_secs(5);
    let served = tokio::time::timeout(limit, waiting.as_mut()).await;
    test_clock::stop();
    assert!(matches!(served, Ok(Ok(_))), "served once the queue has run");
}
