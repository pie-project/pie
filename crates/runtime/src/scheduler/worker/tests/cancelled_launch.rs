use super::*;
use futures::FutureExt;

#[test]
fn cancelled_launch_leaves_queue_when_prelaunch_copy_succeeds() {
    let pid = ProcessId::from_u128(9);
    let mut request = refused_request(9);
    request.process_id = Some(pid);
    request.prelaunch_state_copy = Some(StateCopy::default());
    request.completion = WorkItemCompletion::deferred_with_guard(None);
    let completion = request.completion.clone();
    let mut pending = PendingQueue::default();
    BatchScheduler::queue_attempt(&mut pending, *request);

    // The lane has taken the copy and has yet to reply.
    let Some(QueuedItem::PreLaunchCopy {
        plan,
        logical_completion,
        process_id,
        pipeline_id,
    }) = pending.pop_front()
    else {
        panic!("the copy must be queued ahead of the launch");
    };
    let mut controls = InFlightControls::default();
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
    BatchScheduler::enqueue_item(
        &mut pending,
        &mut HashSet::new(),
        &mut controls,
        &HashMap::new(),
        refused_limits(),
        16,
        &mut false,
        &mut CohortScheduler::new(1, 1, 64, 4096),
        SchedulerItem::PipelineLeave(pid, None, LeaveKind::Terminate, None),
    );
    assert!(matches!(pending.front(), Some(QueuedItem::Launch(_))));
    assert!(completion.cancel_requested());

    controls.settling[0].state = ControlSlotState::Ready(SubmissionCompletion::ready());
    BatchScheduler::retire_ready_control(&mut controls, &mut pending);

    let answer = completion.now_or_never();
    assert!(
        pending.is_empty() && matches!(&answer, Some(Err(_))),
        "after the copy succeeded, {} queued items remained and the launch waiter got {answer:?}",
        pending.len()
    );
}
