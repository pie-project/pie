use super::*;
use futures::FutureExt;

#[test]
fn cancelled_launch_leaves_queue_when_prelaunch_copy_succeeds() {
    cancelled_launch_after_copy(None);
}

#[test]
fn successful_copy_preserves_frame_capacity_refusal() {
    let error = cancelled_launch_after_copy(Some("frame capacity refused"));
    assert_eq!(error, "scheduler: frame capacity refused");
}

fn cancelled_launch_after_copy(frame_refusal: Option<&str>) -> String {
    let pid = ProcessId::from_u128(9);
    let mut request = refused_request(9);
    request.process_id = Some(pid);
    request.prelaunch_state_copy = Some(StateCopy::default());
    request.completion = WorkItemCompletion::deferred_with_guard(None);
    let completion = request.completion.clone();
    let instance = request.instance_id;
    let bound = crate::engine::BoundInstance::new(
        &::engine::BoundInstance {
            id: instance,
            program: ::engine::ProgramId::default(),
            geometry: eta_ir::registry::GeometryClass::default(),
            standing_guest_bytes: 0,
        },
        0,
    );
    let mut instances = HashMap::from([(instance, TrackedInstance::from_bound(&bound))]);
    let mut pending = PendingQueue::default();
    let mut controls = InFlightControls::default();
    let mut terminated = HashSet::new();
    let mut policy = CohortScheduler::new(1, 1, 64, 4096);
    BatchScheduler::enqueue_item(
        &mut pending,
        &mut Vec::new(),
        &mut terminated,
        &mut controls,
        &instances,
        refused_limits(),
        16,
        &mut false,
        &mut policy,
        SchedulerItem::Launch { pending: *request },
    );

    // The lane has taken the copy, but has yet to reply.
    let Some(QueuedItem::PreLaunchCopy {
        plan,
        logical_completion,
        process_id,
        pipeline_id,
    }) = pending.pop_front()
    else {
        panic!("the copy must be queued ahead of the launch");
    };
    controls.push(PendingControl {
        state: ControlSlotState::Posted { id: 41 },
        logical_completion: Some(logical_completion),
        process_id,
        pipeline_id,
        tracked_completion: None,
        operation: plan.label(),
        holds_launches: true,
        prelaunch: true,
        what: plan.describe(),
        since: crate::rt::Instant::now(),
    });
    if let Some(refusal) = frame_refusal {
        let Some(QueuedItem::Launch(launch)) = pending.front() else {
            panic!("the launch must still be queued");
        };
        let fire = launch.fire_id;
        BatchScheduler::reject_fires_queued(&mut pending, &[fire], refusal);
        assert!(pending.is_empty());
    }
    BatchScheduler::enqueue_item(
        &mut pending,
        &mut Vec::new(),
        &mut terminated,
        &mut controls,
        &instances,
        refused_limits(),
        16,
        &mut false,
        &mut policy,
        SchedulerItem::PipelineLeave(pid, None, LeaveKind::Terminate, None),
    );
    assert!(completion.cancel_requested());
    assert_eq!(completion.is_settled(), frame_refusal.is_some());
    if frame_refusal.is_none() {
        assert!(matches!(pending.front(), Some(QueuedItem::Launch(_))));
    }

    let (rollback, _rx) = tokio::sync::mpsc::unbounded_channel();
    BatchScheduler::apply_control_commit(
        41,
        LaneCommit::AsyncControl {
            result: Ok(SubmissionCompletion::ready()),
        },
        &mut controls,
        &mut instances,
        &mut policy,
        &rollback,
        0,
    );
    assert!(BatchScheduler::retire_ready_control(
        &mut controls,
        &mut pending
    ));
    assert!(controls.is_empty());

    let stats = Arc::new(SchedulerStats::default());
    let mut lane = Lane::spawn(0, None, Arc::clone(&stats));
    let mut launches = VecDeque::new();
    BatchScheduler::dispatch_ready_items(
        &lane,
        &mut LaneReplies::default(),
        &mut instances,
        &mut pending,
        &mut launches,
        &mut controls,
        16,
        refused_limits(),
        &stats,
        &mut policy,
        &mut ScanCache::default(),
        &mut SlotBuffer::new(),
        false,
    );
    lane.shutdown();

    let answer = completion.now_or_never();
    assert!(launches.is_empty(), "the cancelled launch must never post");
    assert!(
        pending.is_empty() && matches!(&answer, Some(Err(_))),
        "after the copy succeeded, {} queued items remained and the launch waiter got {answer:?}",
        pending.len()
    );
    answer.unwrap().unwrap_err().to_string()
}
