use super::*;

fn pid() -> ProcessId {
    ProcessId::new_v4()
}

fn stamp(lane: ProcessId, seq: u64, slot: u32, fires: u32) -> FrameStamp {
    FrameStamp {
        lane,
        seq,
        slot,
        fires,
    }
}

fn plan(policy: &mut FramePolicy, queued: &QueuedFireIds, now: Instant) -> FramePlan {
    policy.plan_dispatch(queued, &HashSet::new(), false, now)
}

/// As [`plan`], with a frame of the policy's in flight on the device:
/// a lane whose guest computes is held for (only an idle device seals
/// past a quiet one).
fn plan_in_flight(policy: &mut FramePolicy, queued: &QueuedFireIds, now: Instant) -> FramePlan {
    policy.plan_dispatch(queued, &HashSet::new(), true, now)
}

fn fires(plan: &FramePlan) -> Vec<u64> {
    match plan {
        FramePlan::Dispatch(waves) => waves.iter().flatten().copied().collect(),
        plan => panic!("expected a frame dispatch, got {plan:?}"),
    }
}

#[test]
fn frame_every_case() {
    seals_complete_lanes_and_orders_waves_by_slot();
    incomplete_lane_holds_the_seal_until_it_completes();
    a_pipelines_fire_posted_behind_a_later_one_is_refused_by_name();
    a_fire_taken_back_goes_again_unless_its_later_fire_landed();
    a_lane_closed_by_a_park_keeps_its_order_record();
    fires_sent_back_behind_one_refused_room_go_again_in_order();
    processes_over_the_execution_permits_joining_together_all_finish();
    prompts_arriving_together_wait_for_each_other_on_an_idle_device();
    a_lone_arrival_and_a_busy_device_hold_for_no_one();
    a_process_waiting_on_its_last_pass_holds_none_of_its_own_lanes();
    another_process_s_missing_lane_still_holds_a_waiting_one();
    a_read_among_joined_passes_holds_the_step_for_its_siblings();
    a_process_waiting_on_two_passes_holds_its_lanes_until_both_land();
    a_guest_every_task_of_which_waits_lets_its_idle_lanes_wait();
    quiet_guests_hold_no_other_lane();
    guests_waiting_on_their_clients_hold_no_one_until_input_comes();
    lanes_submitting_one_by_one_after_a_landing_share_one_frame();
    lanes_opened_after_a_pause_share_one_frame();
    a_guest_taking_input_extends_no_other_s_time();
    a_slow_guest_is_held_for_again_once_it_submits_in_time();
    lanes_without_kv_half_a_step_apart_share_the_third_step();
    a_lane_off_rows_without_kv_and_nothing_queued_holds_no_one();
    more_lanes_without_kv_than_a_frame_holds_take_turns();
}

/// Twelve lanes without kv, every step submitted, five to a frame: each
/// rides as many frames as the others, within two.
fn more_lanes_without_kv_than_a_frame_holds_take_turns() {
    const LANES: usize = 12;
    const STEPS: u64 = 40;
    let mut policy = FramePolicy::new(2, 64, 46_341, None);
    let lanes: Vec<ProcessId> = (0..LANES).map(|_| pid()).collect();
    for step in 0..STEPS {
        for (at, &lane) in (0..).zip(&lanes) {
            let stamp = stamp(lane, step, 0, 1);
            let fire = at * STEPS + step;
            policy.on_fire_reading(stamp, Some(lane), fire, 8346, 4, 0, 8346, 0, true);
        }
    }
    let queued: QueuedFireIds = (0..LANES as u64 * STEPS).collect();
    let mut in_flight: VecDeque<Vec<ProcessId>> = VecDeque::new();
    let mut rode = [0u64; LANES];
    for _ in 0..STEPS {
        while in_flight.len() < 2 {
            let (now, executing) = (Instant::now(), !in_flight.is_empty());
            let plan = policy.plan_dispatch(&queued, &HashSet::new(), executing, now);
            let FramePlan::Dispatch(waves) = plan else {
                break;
            };
            let of = |&fire: &u64| (fire / STEPS) as usize;
            let frame: Vec<usize> = waves.iter().flatten().map(of).collect();
            frame.iter().for_each(|&at| rode[at] += 1);
            let frame: Vec<ProcessId> = frame.iter().map(|&at| lanes[at]).collect();
            policy.on_frame_posted(frame.clone(), now);
            in_flight.push_back(frame);
        }
        policy.on_frame_retired(in_flight.pop_front().unwrap_or_default());
    }
    let (least, most) = (rode.iter().min(), rode.iter().max());
    assert!(
        most.unwrap() - least.unwrap() <= 2,
        "frames ridden: {rode:?}"
    );
}

/// `lanes`, each its own owner, fired and landed together once, in a frame
/// of `took`.
fn landed_together(k: usize, lanes: &[ProcessId], took: Duration) -> FramePolicy {
    let mut policy = FramePolicy::new(k, 64, 4096, None);
    for (at, &lane) in lanes.iter().enumerate() {
        policy.on_fire_enqueued(stamp(lane, 0, 0, 1), Some(lane), at as u64, 1, 1);
    }
    let queued: QueuedFireIds = (0..lanes.len() as u64).collect();
    let sealed = fires(&plan(&mut policy, &queued, Instant::now()));
    assert_eq!(sealed.len(), lanes.len());
    policy.on_frame_posted(lanes.iter().copied(), Instant::now() - took);
    policy.on_frame_retired(lanes.iter().copied());
    policy
}

/// Two of three guests go quiet, one of them with a frame begun, and no
/// one tells why: the third is held for them as long as the frame
/// that landed took, then goes on frame after frame. One of them back
/// shares its frames.
fn quiet_guests_hold_no_other_lane() {
    let lanes = [pid(), pid(), pid()];
    let mut policy = landed_together(2, &lanes, Duration::from_millis(20));
    let landed = Instant::now();
    policy.on_fire_enqueued(stamp(lanes[1], 1, 0, 2), Some(lanes[1]), 10, 1, 1);
    policy.on_fire_enqueued(stamp(lanes[2], 1, 0, 1), Some(lanes[2]), 11, 1, 1);
    let queued: QueuedFireIds = [10, 11].into_iter().collect();
    assert!(matches!(
        plan(&mut policy, &queued, landed + Duration::from_millis(15)),
        FramePlan::Hold(_)
    ));
    let mut sealed = fires(&plan(
        &mut policy,
        &queued,
        landed + Duration::from_millis(25),
    ));
    sealed.sort_unstable();
    assert_eq!(sealed, vec![10, 11], "with what the quiet one had begun");
    for step in 2..5 {
        policy.on_frame_posted([lanes[2]], landed);
        policy.on_frame_retired([lanes[2]]);
        policy.on_fire_enqueued(stamp(lanes[2], step, 0, 1), Some(lanes[2]), step, 1, 1);
        let queued: QueuedFireIds = [step].into_iter().collect();
        assert_eq!(fires(&plan(&mut policy, &queued, landed)), vec![step]);
    }
    policy.on_frame_posted([lanes[2]], landed);
    policy.on_fire_enqueued(stamp(lanes[0], 1, 0, 1), Some(lanes[0]), 20, 1, 1);
    let queued: QueuedFireIds = [20].into_iter().collect();
    assert_eq!(fires(&plan_in_flight(&mut policy, &queued, landed)), [20]);
    policy.on_frame_posted([lanes[0]], landed);
    policy.on_frame_retired([lanes[2]]);
    policy.on_frame_retired([lanes[0]]);
    policy.on_fire_enqueued(stamp(lanes[2], 5, 0, 1), Some(lanes[2]), 21, 1, 1);
    let queued: QueuedFireIds = [21].into_iter().collect();
    assert!(matches!(
        plan(&mut policy, &queued, landed),
        FramePlan::Hold(_)
    ));
    policy.on_fire_enqueued(stamp(lanes[0], 2, 0, 1), Some(lanes[0]), 22, 1, 1);
    let queued: QueuedFireIds = [21, 22].into_iter().collect();
    assert_eq!(fires(&plan(&mut policy, &queued, landed)).len(), 2);
}

/// Two of three guests wait on their clients: the third goes at once, a
/// frame in flight or none. Their input come, they are expected again, and
/// one frame takes all three.
fn guests_waiting_on_their_clients_hold_no_one_until_input_comes() {
    let lanes = [pid(), pid(), pid()];
    let mut policy = landed_together(2, &lanes, Duration::from_millis(20));
    let landed = Instant::now();
    policy.on_owner_away(lanes[0]);
    policy.on_owner_away(lanes[1]);
    policy.on_fire_enqueued(stamp(lanes[2], 1, 0, 1), Some(lanes[2]), 10, 1, 1);
    let queued: QueuedFireIds = [10].into_iter().collect();
    assert_eq!(fires(&plan_in_flight(&mut policy, &queued, landed)), [10]);
    policy.on_frame_posted([lanes[2]], landed);
    policy.on_frame_retired([lanes[2]]);
    policy.on_guest_runs(lanes[0]);
    policy.on_guest_runs(lanes[1]);
    for (at, &lane) in lanes.iter().enumerate().rev() {
        let queued: QueuedFireIds = (20 + at as u64 + 1..23).collect();
        assert!(!matches!(
            plan(&mut policy, &queued, landed),
            FramePlan::Dispatch(_)
        ));
        let seq = if at == 2 { 2 } else { 1 };
        policy.on_fire_enqueued(stamp(lane, seq, 0, 1), Some(lane), 20 + at as u64, 1, 1);
    }
    let queued: QueuedFireIds = (20..23).collect();
    assert_eq!(fires(&plan(&mut policy, &queued, landed)).len(), 3);
}

/// Sixteen guests computing after one landing submit one by one, the
/// device idle, 15 ms from first to last behind a frame of 20: one frame
/// takes them all.
fn lanes_submitting_one_by_one_after_a_landing_share_one_frame() {
    let lanes: Vec<ProcessId> = (0..16).map(|_| pid()).collect();
    let mut policy = landed_together(1, &lanes, Duration::from_millis(20));
    let landed = Instant::now();
    for (at, &lane) in lanes.iter().enumerate() {
        let (now, at) = (landed + Duration::from_millis(at as u64), at as u64);
        let queued: QueuedFireIds = (100..100 + at).collect();
        assert!(!matches!(
            plan(&mut policy, &queued, now),
            FramePlan::Dispatch(_)
        ));
        policy.on_fire_enqueued(stamp(lane, 1, 0, 1), Some(lane), 100 + at, 1, 1);
    }
    let queued: QueuedFireIds = (100..116).collect();
    assert_eq!(fires(&plan(&mut policy, &queued, landed)).len(), 16);
}

/// Everything `policy` knows happened `ago`.
fn age(policy: &mut FramePolicy, ago: Duration) {
    let then = Instant::now() - ago;
    policy.last_retire_at = Some(then);
    for lane in policy.lanes.values_mut() {
        lane.expected_since = then;
        lane.retired_at = Some(then);
    }
}

/// Eight lanes open together long after the last landing and submit one by
/// one: each is expected from its own opening, and one frame takes them.
fn lanes_opened_after_a_pause_share_one_frame() {
    let mut policy = landed_together(1, &[pid()], Duration::from_millis(20));
    age(&mut policy, Duration::from_millis(80));
    let first = *policy.lanes.keys().next().unwrap();
    policy.on_lane_leave(first, Some(first), true);
    let lanes: Vec<ProcessId> = (0..8).map(|_| pid()).collect();
    lanes
        .iter()
        .for_each(|&lane| policy.on_lane_open(lane, lane));
    let opened = Instant::now();
    for (at, &lane) in lanes.iter().enumerate() {
        let queued: QueuedFireIds = (100..100 + at as u64).collect();
        assert!(!matches!(
            plan(&mut policy, &queued, opened),
            FramePlan::Dispatch(_)
        ));
        policy.on_fire_enqueued(stamp(lane, 0, 0, 1), Some(lane), 100 + at as u64, 1, 1);
    }
    let queued: QueuedFireIds = (100..108).collect();
    assert_eq!(fires(&plan(&mut policy, &queued, opened)).len(), 8);
}

/// One guest quiet for a reason no one told, one with its pass queued, one
/// that takes its client's input again and again and submits nothing: the
/// pass goes without the quiet one, whose time the third's input leaves as
/// it was.
fn a_guest_taking_input_extends_no_other_s_time() {
    let lanes = [pid(), pid(), pid()];
    let mut policy = landed_together(1, &lanes, Duration::from_millis(20));
    policy.on_owner_away(lanes[2]);
    policy.on_fire_enqueued(stamp(lanes[1], 1, 0, 1), Some(lanes[1]), 10, 1, 1);
    age(&mut policy, Duration::from_millis(30));
    policy.on_guest_runs(lanes[2]);
    policy.on_owner_away(lanes[2]);
    let queued: QueuedFireIds = [10].into_iter().collect();
    assert_eq!(fires(&plan(&mut policy, &queued, Instant::now())), [10]);
}

/// A guest slower than a frame holds its neighbour once: back, it rides
/// along where it can, and the neighbour's frames go at once, until it
/// submits in time.
fn a_slow_guest_is_held_for_again_once_it_submits_in_time() {
    let lanes = [pid(), pid()];
    let mut policy = landed_together(1, &lanes, Duration::from_millis(20));
    age(&mut policy, Duration::from_millis(30));
    let go = |policy: &mut FramePolicy, at: usize, seq: u64, id: u64| {
        policy.on_fire_enqueued(stamp(lanes[at], seq, 0, 1), Some(lanes[at]), id, 1, 1);
        let queued: QueuedFireIds = [id].into_iter().collect();
        plan(policy, &queued, Instant::now())
    };
    let land = |policy: &mut FramePolicy, at: usize| {
        policy.on_frame_posted([lanes[at]], Instant::now() - Duration::from_millis(20));
        policy.on_frame_retired([lanes[at]]);
    };
    assert_eq!(fires(&go(&mut policy, 1, 1, 10)), [10], "its time is up");
    policy.on_frame_posted([lanes[1]], Instant::now());
    policy.on_fire_enqueued(stamp(lanes[0], 1, 0, 1), Some(lanes[0]), 11, 1, 1);
    policy.on_frame_retired([lanes[1]]);
    let queued: QueuedFireIds = [11, 12].into_iter().collect();
    policy.on_fire_enqueued(stamp(lanes[1], 2, 0, 1), Some(lanes[1]), 12, 1, 1);
    assert_eq!(fires(&plan(&mut policy, &queued, Instant::now())).len(), 2);
    land(&mut policy, 0);
    land(&mut policy, 1);
    assert_eq!(
        fires(&go(&mut policy, 1, 3, 13)),
        [13],
        "slow: not held for"
    );
    policy.on_frame_posted([lanes[1]], Instant::now());
    policy.on_fire_enqueued(stamp(lanes[0], 2, 0, 1), Some(lanes[0]), 14, 1, 1);
    let queued: QueuedFireIds = [14].into_iter().collect();
    assert_eq!(
        fires(&plan_in_flight(&mut policy, &queued, Instant::now())),
        [14]
    );
    policy.on_frame_retired([lanes[1]]);
    land(&mut policy, 0);
    assert!(
        matches!(go(&mut policy, 1, 4, 15), FramePlan::Hold(_)),
        "it submitted in time"
    );
}

/// Three lanes without kv fire passes of several rows, one each or two in
/// step, then two have nothing queued, their guests computing: the third's
/// next pass goes without them, a frame in flight or none.
fn a_lane_off_rows_without_kv_and_nothing_queued_holds_no_one() {
    for (ahead, executing) in [(1, false), (1, true), (2, false), (2, true)] {
        let mut policy = FramePolicy::new(2, 64, 46_341, None);
        let lanes = [pid(), pid(), pid()];
        let submit = |policy: &mut FramePolicy, at: usize, step: u64| {
            let (lane, fire) = (lanes[at], step * 3 + at as u64);
            let stamp = stamp(lane, step, 0, 1);
            policy.on_fire_reading(stamp, Some(lane), fire, 8346, 4, 0, 8346, 0, true);
        };
        for step in 0..ahead {
            (0..3).for_each(|at| submit(&mut policy, at, step));
        }
        let queued: QueuedFireIds = (0..9).collect();
        let t0 = Instant::now();
        for step in 0..ahead {
            assert_eq!(fires(&plan(&mut policy, &queued, t0)).len(), 3);
            policy.on_frame_posted(lanes, t0);
            if step + 1 < ahead || !executing {
                policy.on_frame_retired(lanes);
            }
        }
        submit(&mut policy, 2, ahead);
        let plan = policy.plan_dispatch(&queued, &HashSet::new(), executing, t0);
        assert_eq!(fires(&plan), vec![ahead * 3 + 2], "{ahead} {executing}");
    }
}

/// Two lanes without kv, the second arriving while the first's step runs,
/// each keeping `ahead` steps submitted: by the third step one frame takes
/// both, and every later one does. One leaving holds the other no longer.
fn lanes_without_kv_half_a_step_apart_share_the_third_step() {
    const STEPS: u64 = 6;
    for ahead in [2, STEPS] {
        let mut policy = FramePolicy::new(2, 64, 46_341, None);
        let lanes = [pid(), pid()];
        let (mut submitted, mut landed) = ([0u64; 2], [0u64; 2]);
        let queued: QueuedFireIds = (0..2 * STEPS).collect();
        let mut in_flight: VecDeque<Vec<usize>> = VecDeque::new();
        let mut members: Vec<usize> = Vec::new();
        for landing in 0..=2 * STEPS {
            for at in 0..lanes.len().min(1 + landing as usize) {
                while submitted[at] < STEPS.min(landed[at] + ahead) {
                    let stamp = stamp(lanes[at], submitted[at], 0, 1);
                    let fire = at as u64 * STEPS + submitted[at];
                    policy.on_fire_reading(stamp, Some(lanes[at]), fire, 8346, 4, 0, 8346, 0, true);
                    submitted[at] += 1;
                }
            }
            while in_flight.len() < 2 {
                let (now, executing) = (Instant::now(), !in_flight.is_empty());
                let plan = policy.plan_dispatch(&queued, &HashSet::new(), executing, now);
                let FramePlan::Dispatch(waves) = plan else {
                    break;
                };
                let of = |&fire: &u64| (fire / STEPS) as usize;
                let frame: Vec<usize> = waves.iter().flatten().map(of).collect();
                policy.on_frame_posted(frame.iter().map(|&at| lanes[at]), now);
                members.push(frame.len());
                in_flight.push_back(frame);
            }
            let frame = in_flight.pop_front().unwrap_or_default();
            policy.on_frame_retired(frame.iter().map(|&at| lanes[at]));
            for at in frame {
                landed[at] += 1;
                if landed[at] == STEPS {
                    policy.on_lane_leave(lanes[at], Some(lanes[at]), false);
                }
            }
        }
        assert_eq!(members, [1, 1, 2, 2, 2, 2, 1, 1], "{ahead} steps ahead");
    }
}

/// A guest reads one lane's pass from a task (its read marks only that
/// lane) while another task of it may yet submit on its siblings: the
/// frame holds for them. Once every task of it waits, its fires are told
/// as its whole guest's, and the frame goes; run again, its siblings are
/// held for again.
fn a_guest_every_task_of_which_waits_lets_its_idle_lanes_wait() {
    // (before any lane opens: however slowly this runs, none was quiet yet)
    let t0 = Instant::now();
    let mut policy = FramePolicy::new(4, 64, 4096, None);
    let owner = pid();
    let lanes: Vec<ProcessId> = (0..3).map(|_| pid()).collect();
    for &lane in &lanes {
        policy.on_lane_open(lane, owner);
    }
    policy.on_fire_enqueued(stamp(lanes[0], 0, 0, 1), Some(owner), 1, 1, 1);
    let read = crate::engine::WorkItemCompletion::new(1, 0);
    policy.on_lane_waits(lanes[0], read.clone(), false);
    let queued: QueuedFireIds = [1].into_iter().collect();
    assert!(
        matches!(plan(&mut policy, &queued, t0), FramePlan::Hold(_)),
        "a task still runnable may submit on its siblings"
    );
    policy.on_lane_waits(lanes[0], read.clone(), true);
    assert_eq!(
        fires(&plan(&mut policy, &queued, t0)),
        vec![1],
        "every task waits: no sibling submits before the pass lands"
    );
    policy.on_fire_enqueued(stamp(lanes[0], 1, 0, 1), Some(owner), 2, 1, 1);
    let next = crate::engine::WorkItemCompletion::new(2, 0);
    policy.on_lane_waits(lanes[0], next.clone(), true);
    policy.on_guest_runs(owner);
    let queued: QueuedFireIds = [2].into_iter().collect();
    assert!(
        matches!(plan(&mut policy, &queued, t0), FramePlan::Hold(_)),
        "run again, it may submit on its siblings"
    );
}

/// One lane's read while the guest's other tasks run on (a step's passes
/// joined, each read as it lands) marks only that lane: its siblings
/// submit right after, and one frame takes them all.
fn a_read_among_joined_passes_holds_the_step_for_its_siblings() {
    // (before any lane opens: however slowly this runs, none was quiet yet)
    let t0 = Instant::now();
    let mut policy = FramePolicy::new(4, 64, 4096, None);
    let owner = pid();
    let lanes: Vec<ProcessId> = (0..3).map(|_| pid()).collect();
    for &lane in &lanes {
        policy.on_lane_open(lane, owner);
    }
    policy.on_fire_enqueued(stamp(lanes[0], 0, 0, 1), Some(owner), 1, 1, 1);
    policy.on_lane_waits(
        lanes[0],
        crate::engine::WorkItemCompletion::new(1, 0),
        false,
    );
    let queued: QueuedFireIds = [1].into_iter().collect();
    assert!(
        matches!(plan(&mut policy, &queued, t0), FramePlan::Hold(_)),
        "its siblings may yet submit: the frame holds for them"
    );
    policy.on_fire_enqueued(stamp(lanes[1], 0, 0, 1), Some(owner), 2, 1, 1);
    policy.on_fire_enqueued(stamp(lanes[2], 0, 0, 1), Some(owner), 3, 1, 1);
    let queued: QueuedFireIds = [1, 2, 3].into_iter().collect();
    let mut sealed = fires(&plan(&mut policy, &queued, t0 + Duration::from_millis(1)));
    sealed.sort_unstable();
    assert_eq!(sealed, vec![1, 2, 3], "one frame takes the step");
}

/// A suspended guest waiting on a second pass while its first is still
/// unsettled: the first landing leaves its idle lanes waiting on the
/// second, and the second's frame goes without them.
fn a_process_waiting_on_two_passes_holds_its_lanes_until_both_land() {
    let mut policy = FramePolicy::new(4, 64, 4096, None);
    let owner = pid();
    let (first, second, idle) = (pid(), pid(), pid());
    for lane in [first, second, idle] {
        policy.on_lane_open(lane, owner);
    }
    let a = crate::engine::WorkItemCompletion::new(10, 0);
    let b = crate::engine::WorkItemCompletion::new(20, 0);
    policy.on_lane_waits(first, a.clone(), true);
    policy.on_fire_enqueued(stamp(second, 0, 0, 1), Some(owner), 20, 1, 1);
    policy.on_lane_waits(second, b.clone(), true);
    policy.on_lane_waits(second, b, true);
    assert_eq!(
        policy.guest_waits[&owner].len(),
        2,
        "a fire told twice is held once"
    );
    a.reject("landed");
    let queued: QueuedFireIds = [20].into_iter().collect();
    assert_eq!(
        fires(&plan_in_flight(&mut policy, &queued, Instant::now())),
        vec![20],
        "its lanes still wait on the second pass"
    );
}

/// A process opens one lane a picture and submits on the last alone (its
/// group's others went before), then waits on that pass's output: none of
/// its other lanes submits before it lands. They held the frame of that
/// pass, which held the guest: the frame now goes without them.
fn a_process_waiting_on_its_last_pass_holds_none_of_its_own_lanes() {
    // (before any lane opens: however slowly this runs, none was quiet yet)
    let t0 = Instant::now();
    let mut policy = FramePolicy::new(4, 64, 4096, None);
    let owner = pid();
    let lanes: Vec<ProcessId> = (0..4).map(|_| pid()).collect();
    for &lane in &lanes {
        policy.on_lane_open(lane, owner);
    }
    let last = lanes[3];
    policy.on_fire_enqueued(stamp(last, 0, 0, 1), Some(owner), 4, 1, 1);
    let queued: QueuedFireIds = [4].into_iter().collect();
    assert!(
        matches!(plan(&mut policy, &queued, t0), FramePlan::Hold(_)),
        "three lanes of the process are expected"
    );
    policy.on_lane_waits(last, crate::engine::WorkItemCompletion::new(4, 0), true);
    assert_eq!(
        fires(&plan(&mut policy, &queued, t0 + Duration::from_millis(1))),
        vec![4],
        "the process waits on this pass: its idle lanes hold it no longer"
    );
}

/// As above, with a lane of another process also open and idle: it may
/// still submit, so the frame waits for it, the waiting process's own
/// lanes aside.
fn another_process_s_missing_lane_still_holds_a_waiting_one() {
    // (before any lane opens: however slowly this runs, none was quiet yet)
    let t0 = Instant::now();
    let mut policy = FramePolicy::new(4, 64, 4096, None);
    let (owner, other) = (pid(), pid());
    let (mine, idle, theirs) = (pid(), pid(), pid());
    policy.on_lane_open(mine, owner);
    policy.on_lane_open(idle, owner);
    policy.on_lane_open(theirs, other);
    policy.on_fire_enqueued(stamp(mine, 0, 0, 1), Some(owner), 7, 1, 1);
    policy.on_lane_waits(mine, crate::engine::WorkItemCompletion::new(7, 0), true);
    let queued: QueuedFireIds = [7].into_iter().collect();
    for at in [t0, t0 + Duration::from_millis(1)] {
        assert!(
            matches!(
                plan_in_flight(&mut policy, &queued, at),
                FramePlan::Hold(_) | FramePlan::Park
            ),
            "another process's lane is expected"
        );
    }
    policy.on_fire_enqueued(stamp(theirs, 0, 0, 1), Some(other), 8, 1, 1);
    let queued: QueuedFireIds = [7, 8].into_iter().collect();
    let mut sealed = fires(&plan(&mut policy, &queued, t0 + Duration::from_millis(2)));
    sealed.sort_unstable();
    assert_eq!(
        sealed,
        vec![7, 8],
        "it seals once the other process submits"
    );
}

/// More processes than execution permits arrive together (lanes would
/// be missing from the first frame, their processes waiting at the
/// execution gate with no permit left). A lane is
/// expected from its opening, so it opens only once its process is
/// admitted past the bind and execution gates (`Pipeline::new` admits
/// first). Opened while its process waited at a gate, frames would wait on
/// lanes that cannot submit.
/// Modelled as the host drives the frame: admitted processes open their
/// lane and submit a step at a time, gated ones only queue, and one
/// finishing hands its permit to the next. Every process finishes.
fn processes_over_the_execution_permits_joining_together_all_finish() {
    const PROCESSES: usize = 8;
    const PERMITS: usize = 2;
    const STEPS: u64 = 3;
    let mut policy = FramePolicy::new(1, 64, 4096, None);
    policy.preload_free_slots(PERMITS);
    let owners: Vec<ProcessId> = (0..PROCESSES).map(|_| pid()).collect();
    let lanes: Vec<ProcessId> = (0..PROCESSES).map(|_| pid()).collect();
    let mut admitted = [false; PROCESSES];
    let mut done = [false; PROCESSES];
    let mut submitted = [0u64; PROCESSES];
    let mut retired = [0u64; PROCESSES];
    let mut fire_of: HashMap<u64, usize> = HashMap::new();
    let mut queued: Vec<u64> = Vec::new();
    let mut next_id = 1u64;
    let mut free = PERMITS;
    let mut now = Instant::now();
    // All arrive together and queue at the gate.
    owners
        .iter()
        .for_each(|&owner| policy.on_admission_queued(owner));
    let mut stalled = 0;
    for _round in 0..PROCESSES * STEPS as usize * 8 {
        if done.iter().all(|d| *d) || stalled > 8 {
            break;
        }
        // The gate grants in arrival order while permits are free.
        for at in 0..PROCESSES {
            if free > 0 && !admitted[at] && !done[at] {
                free -= 1;
                admitted[at] = true;
                policy.on_execution_slot_consumed(owners[at]);
                policy.on_lane_open(lanes[at], owners[at]);
            }
        }
        // Each admitted process submits its next step once its last
        // landed (its guest reads the token first).
        for at in 0..PROCESSES {
            if admitted[at] && !done[at] && submitted[at] == retired[at] && submitted[at] < STEPS {
                policy.on_fire_enqueued(
                    stamp(lanes[at], submitted[at], 0, 1),
                    Some(owners[at]),
                    next_id,
                    1,
                    1,
                );
                fire_of.insert(next_id, at);
                queued.push(next_id);
                next_id += 1;
                submitted[at] += 1;
            }
        }
        now += Duration::from_millis(5);
        let ids: QueuedFireIds = queued.iter().copied().collect();
        let mut progressed = false;
        if let FramePlan::Dispatch(waves) = plan(&mut policy, &ids, now) {
            let posted: Vec<u64> = waves.iter().flatten().copied().collect();
            queued.retain(|id| !posted.contains(id));
            let members: Vec<ProcessId> = posted.iter().map(|id| lanes[fire_of[id]]).collect();
            policy.on_frame_posted(members.clone(), now);
            policy.on_frame_retired(members);
            for id in &posted {
                retired[fire_of[id]] += 1;
            }
            progressed = !posted.is_empty();
        }
        // A process whose last step landed ends: its lane closes and
        // its permit goes to the next at the gate.
        for at in 0..PROCESSES {
            if admitted[at] && !done[at] && retired[at] == STEPS {
                done[at] = true;
                policy.on_lane_leave(lanes[at], Some(owners[at]), false);
                policy.on_slotted_terminate(owners[at]);
                policy.on_process_leave(owners[at]);
                policy.on_execution_slot_released(owners[at]);
                free += 1;
                progressed = true;
            }
        }
        stalled = if progressed { 0 } else { stalled + 1 };
    }
    let finished = done.iter().filter(|d| **d).count();
    assert_eq!(
        finished,
        PROCESSES,
        "every process over the permits finishes: {}",
        policy.debug_summary()
    );
}

/// A frame held out under the cap whose raise is refused by name (it
/// never fits beside its owner's own state) leaves with its fires, for
/// the scheduler to fail: nothing is held for it after, and another
/// owner's held frame is kept.
#[test]
fn a_held_frame_whose_raise_is_refused_leaves_with_its_fires() {
    let mut policy = FramePolicy::new(2, 4096, 1 << 20, None);
    let (lane, other) = (pid(), pid());
    policy.cap_fires(128);
    policy.on_fire_enqueued(stamp(lane, 0, 0, 1), Some(lane), 7, 512, 1);
    policy.on_fire_enqueued(stamp(other, 0, 0, 1), Some(other), 8, 256, 1);
    assert_eq!(policy.cut_owed(), 512, "held, owed");
    assert_eq!(policy.refuse_held(lane), vec![7], "its fires, to fail");
    assert_eq!(policy.cut_owed(), 256, "the other's still held");
    assert!(
        policy.refuse_held(lane).is_empty(),
        "nothing held for it after"
    );
}

/// Each pipeline's fires post in the order it submitted them: one that
/// would post behind a later fire of its pipeline is refused, naming
/// both; other pipelines keep their own order; a pipeline that leaves
/// is forgotten.
fn a_pipelines_fire_posted_behind_a_later_one_is_refused_by_name() {
    let mut policy = FramePolicy::new(2, 64, 4096, None);
    let (a, b) = (pid(), pid());
    assert_eq!(policy.admit_post(a, 5), Ok(()));
    assert_eq!(policy.admit_post(a, 7), Ok(()));
    assert_eq!(
        policy.admit_post(b, 6),
        Ok(()),
        "another pipeline's order is its own"
    );
    assert_eq!(policy.admit_post(a, 6), Err(7), "6 would post after 7");
    assert_eq!(
        policy.admit_post(a, 8),
        Ok(()),
        "the refused fire moved nothing"
    );
    let reason = out_of_order(a, 6, 7);
    assert!(
        reason.contains("fire 6") && reason.contains("later fire 7"),
        "{reason}"
    );
    policy.on_lane_leave(a, None, true);
    assert_eq!(
        policy.admit_post(a, 1),
        Ok(()),
        "a pipeline that left is forgotten"
    );
}

/// Case B at 11,500 MiB: fires 7729 and 7732 of a prompt's pipeline were
/// out when its process parked for room, closing its lane; 7729 came back
/// refused room and went again alone. The close kept no record of 7732, so
/// 7729 posted behind it unrefused, and the lane lost a piece of its
/// prompt. A close by a park keeps the pipeline's order record; it goes
/// with the lane's owner.
fn a_lane_closed_by_a_park_keeps_its_order_record() {
    let mut policy = FramePolicy::new(2, 64, 4096, None);
    let (lane, owner) = (pid(), pid());
    for fire in [7727, 7728, 7729, 7732] {
        assert_eq!(policy.admit_post(lane, fire), Ok(()));
    }
    policy.on_lane_leave(lane, Some(owner), false);
    assert_eq!(
        policy.admit_post(lane, 7729),
        Err(7732),
        "7732 is still out: 7729 does not post behind it"
    );
    policy.on_process_leave(owner);
    assert_eq!(
        policy.admit_post(lane, 1),
        Ok(()),
        "its owner gone, the lane is forgotten"
    );
    // A close with no owner known keeps no record nothing would take back.
    let orphan = pid();
    assert_eq!(policy.admit_post(orphan, 9), Ok(()));
    policy.on_lane_leave(orphan, None, false);
    assert_eq!(policy.admit_post(orphan, 1), Ok(()), "forgotten at once");
}

/// The frames of one pipeline the lane sends back unfired, refused room
/// and behind it (7729; 7732; 7734 to 7736), retire in their order: each
/// takes itself back out of what has posted, and all go again in order,
/// whether the first goes again before the others are back or after.
fn fires_sent_back_behind_one_refused_room_go_again_in_order() {
    let later = [7732, 7734, 7735, 7736];
    for first_goes_early in [false, true] {
        let mut policy = FramePolicy::new(2, 64, 4096, None);
        let lane = pid();
        for fire in [7727, 7728, 7729].into_iter().chain(later) {
            assert_eq!(policy.admit_post(lane, fire), Ok(()));
        }
        policy.unpost(lane, 7729);
        if first_goes_early {
            assert_eq!(policy.admit_post(lane, 7729), Ok(()));
        }
        for fire in later {
            policy.unpost(lane, fire);
        }
        if !first_goes_early {
            assert_eq!(policy.admit_post(lane, 7729), Ok(()));
        }
        for fire in later {
            assert_eq!(policy.admit_post(lane, fire), Ok(()), "fire {fire}");
        }
    }
}

fn seals_complete_lanes_and_orders_waves_by_slot() {
    let mut policy = FramePolicy::new(4, 64, 4096, None);
    let (a, b) = (pid(), pid());
    for slot in 0..4 {
        policy.on_fire_enqueued(stamp(a, 0, slot, 4), Some(a), 100 + slot as u64, 1, 1);
    }
    policy.on_fire_enqueued(stamp(b, 0, 0, 1), Some(b), 200, 37, 1);

    let queued: QueuedFireIds = [100, 101, 102, 103, 200].into_iter().collect();
    let sealed = plan(&mut policy, &queued, Instant::now());
    let FramePlan::Dispatch(waves) = sealed else {
        panic!("expected a whole-frame dispatch");
    };
    assert_eq!(waves.len(), 4);
    assert_eq!(waves[0].len(), 2);
    assert!(waves[0].contains(&100) && waves[0].contains(&200));
    assert_eq!(waves[1], vec![101]);
    assert_eq!(waves[2], vec![102]);
    assert_eq!(waves[3], vec![103]);
}

fn incomplete_lane_holds_the_seal_until_it_completes() {
    let mut policy = FramePolicy::new(2, 64, 4096, None);
    let (fast, slow) = (pid(), pid());
    policy.on_fire_enqueued(stamp(fast, 0, 0, 2), Some(fast), 1, 1, 1);
    policy.on_fire_enqueued(stamp(fast, 0, 1, 2), Some(fast), 2, 1, 1);
    policy.on_fire_enqueued(stamp(slow, 0, 0, 2), Some(slow), 3, 1, 1);

    let queued: QueuedFireIds = [1, 2, 3].into_iter().collect();
    let t0 = Instant::now();
    match plan(&mut policy, &queued, t0) {
        FramePlan::Hold(hold) => {
            assert_eq!(hold, Duration::from_micros(GATHER_POLL_US));
            assert!(hold < QUIET_LEAST);
        }
        plan => panic!("wait-all must hold for the incomplete lane, got {plan:?}"),
    }
    match plan_in_flight(&mut policy, &queued, t0 + Duration::from_secs(60)) {
        FramePlan::Hold(_) | FramePlan::Park => {}
        plan => panic!("held while a frame is in flight, got {plan:?}"),
    }

    policy.on_fire_enqueued(stamp(slow, 0, 1, 2), Some(slow), 4, 1, 1);
    let queued: QueuedFireIds = [1, 2, 3, 4].into_iter().collect();
    let FramePlan::Dispatch(waves) = plan(&mut policy, &queued, Instant::now()) else {
        panic!("all lanes ready: the epoch must seal");
    };
    assert_eq!(waves[0].len(), 2, "dense wave 0 holds BOTH lanes");
    assert!(waves[0].contains(&1) && waves[0].contains(&3));
}

/// A policy under the arrival hold that has measured a prompt frame
/// posted `span` before it landed.
fn holding_after_a_pass(span: Duration) -> FramePolicy {
    let mut policy = FramePolicy::new(1, 64, 4096, None).with_arrival_hold(true);
    let prompt = pid();
    policy.on_fire_enqueued(stamp(prompt, 0, 0, 1), Some(prompt), 1, 30, 1);
    let queued: QueuedFireIds = [1].into_iter().collect();
    assert_eq!(fires(&plan(&mut policy, &queued, Instant::now())), vec![1]);
    policy.on_frame_posted([prompt], Instant::now() - span);
    policy.on_frame_retired([prompt]);
    policy.on_lane_leave(prompt, Some(prompt), true);
    policy
}

/// A prompt pass of 40 ms measured.
fn holding_where_a_pass_is_mostly_fixed() -> FramePolicy {
    holding_after_a_pass(Duration::from_millis(40))
}

/// Processes started together, with the device idle and no concurrency
/// limit (so no execution gate says they came): the first one's prompt
/// waits for the others' rather than going alone and holding theirs behind
/// it, and once all are in they seal in one frame. An arrival that never
/// fires holds the frame for a prompt pass after it arrived, no longer.
fn prompts_arriving_together_wait_for_each_other_on_an_idle_device() {
    let mut policy = holding_where_a_pass_is_mostly_fixed();
    let (a, b, c) = (pid(), pid(), pid());
    for owner in [a, b, c] {
        policy.on_process_arrived(owner);
    }
    let t0 = Instant::now();
    policy.on_fire_enqueued(stamp(a, 0, 0, 1), Some(a), 10, 30, 1);
    let queued: QueuedFireIds = [10].into_iter().collect();
    assert!(
        matches!(plan(&mut policy, &queued, t0), FramePlan::Hold(_)),
        "a's prompt waits for b's and c's"
    );
    policy.on_fire_enqueued(stamp(b, 0, 0, 1), Some(b), 11, 25, 1);
    assert!(
        matches!(
            plan(&mut policy, &[10, 11].into_iter().collect(), Instant::now()),
            FramePlan::Hold(_)
        ),
        "a's and b's prompts wait for c's"
    );
    policy.on_fire_enqueued(stamp(c, 0, 0, 1), Some(c), 12, 40, 1);
    let queued: QueuedFireIds = [10, 11, 12].into_iter().collect();
    let mut sealed = fires(&plan(&mut policy, &queued, Instant::now()));
    sealed.sort_unstable();
    assert_eq!(sealed, vec![10, 11, 12], "all three prefill in one frame");

    let mut policy = holding_where_a_pass_is_mostly_fixed();
    let (d, e, never) = (pid(), pid(), pid());
    for owner in [d, e, never] {
        policy.on_process_arrived(owner);
    }
    let arrived = Instant::now();
    policy.on_fire_enqueued(stamp(d, 0, 0, 1), Some(d), 20, 30, 1);
    policy.on_fire_enqueued(stamp(e, 0, 0, 1), Some(e), 21, 30, 1);
    let queued: QueuedFireIds = [20, 21].into_iter().collect();
    let FramePlan::Hold(_) = plan(&mut policy, &queued, arrived) else {
        panic!("two ready prompts wait for a third arrival");
    };
    let mut sealed = fires(&plan(
        &mut policy,
        &queued,
        arrived + Duration::from_millis(41),
    ));
    sealed.sort_unstable();
    assert_eq!(
        sealed,
        vec![20, 21],
        "a pass after it arrived, the third holds nothing"
    );
}

/// The hold costs a lone request nothing (its own fire is in), nor a
/// prompt arriving beside a running decode (the device is busy), and an
/// engine without it never holds.
fn a_lone_arrival_and_a_busy_device_hold_for_no_one() {
    let mut policy = holding_where_a_pass_is_mostly_fixed();
    let alone = pid();
    policy.on_process_arrived(alone);
    policy.on_fire_enqueued(stamp(alone, 0, 0, 1), Some(alone), 30, 30, 1);
    let queued: QueuedFireIds = [30].into_iter().collect();
    assert_eq!(fires(&plan(&mut policy, &queued, Instant::now())), vec![30]);

    let mut policy = holding_where_a_pass_is_mostly_fixed();
    let (first, second) = (pid(), pid());
    policy.on_process_arrived(first);
    policy.on_process_arrived(second);
    policy.on_fire_enqueued(stamp(first, 0, 0, 1), Some(first), 40, 30, 1);
    let queued: QueuedFireIds = [40].into_iter().collect();
    assert_eq!(
        fires(&plan_in_flight(&mut policy, &queued, Instant::now())),
        vec![40],
        "a busy device does not hold"
    );

    let mut policy = FramePolicy::new(1, 64, 4096, None);
    let (first, second) = (pid(), pid());
    policy.on_process_arrived(first);
    policy.on_process_arrived(second);
    policy.on_fire_enqueued(stamp(first, 0, 0, 1), Some(first), 50, 30, 1);
    let queued: QueuedFireIds = [50].into_iter().collect();
    assert_eq!(
        fires(&plan(&mut policy, &queued, Instant::now())),
        vec![50],
        "without the hold an arrival is not waited for"
    );
}

/// A fire taken back (refused before any step ran) while its pipeline's
/// next fire is out: refused too, both go again, in order. Landed instead,
/// the later fire ran on what the earlier had not written: the earlier is
/// refused by name, naming the one that landed.
fn a_fire_taken_back_goes_again_unless_its_later_fire_landed() {
    let mut policy = FramePolicy::new(2, 64, 4096, None);
    let (a, b) = (pid(), pid());
    for lane in [a, b] {
        assert_eq!(policy.admit_post(lane, 5), Ok(()));
        assert_eq!(policy.admit_post(lane, 6), Ok(()));
        policy.unpost(lane, 5);
    }
    // a's 6 is sent back behind 5: both go again.
    policy.unpost(a, 6);
    assert_eq!(policy.admit_post(a, 5), Ok(()));
    assert_eq!(policy.admit_post(a, 6), Ok(()));
    // b's 6 lands: 5 may not go after it.
    policy.landed(b, 6);
    assert_eq!(
        policy.admit_post(b, 5),
        Err(6),
        "5 would post after 6, which ran"
    );
    assert_eq!(
        policy.admit_post(b, 7),
        Ok(()),
        "the pipeline's next goes on"
    );
    // Its owner gone, a fire of it landing after makes no record again.
    policy.on_process_leave(b);
    policy.landed(b, 7);
    assert!(!policy.posted_through.contains_key(&b));
}
