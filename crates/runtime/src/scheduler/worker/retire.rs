//! What the scheduler takes back: held launches released, launches and
//! control items retired as their completions settle, and replies applied.

use super::*;

impl BatchScheduler {
    /// Fires held for a refused chunk's move whose state has moved go
    /// again, ahead of what is queued, as fires of their own (no frame):
    /// their frame went when they were first sent.
    /// Takes out of `pending` what the pipelines of held fires queued behind
    /// them, launches and the copies that fill what they read: posted ahead
    /// of the held fires, they would read what those have not written.
    pub(super) fn hold_behind(held: &mut [HeldForPlacement], pending: &mut PendingQueue) {
        if held.is_empty() {
            return;
        }
        let holder = |held: &[HeldForPlacement], item: &QueuedItem| {
            let pipeline = match item {
                QueuedItem::Launch(launch) => launch.pipeline_id,
                QueuedItem::PreLaunchCopy { pipeline_id, .. } => *pipeline_id,
                _ => None,
            }?;
            held.iter().rposition(|batch| batch.holds(pipeline))
        };
        if !pending.iter().any(|item| holder(held, item).is_some()) {
            return;
        }
        let mut kept = VecDeque::with_capacity(pending.len());
        for item in std::mem::take(&mut pending.items) {
            match holder(held, &item) {
                Some(at) => held[at].later.push(item),
                None => kept.push_back(item),
            }
        }
        pending.replace(kept);
    }

    /// Takes out of a held batch the fires of processes not resident, with
    /// what their pipelines queued behind them, as a batch of their own.
    fn split_parked(
        planner: Option<&std::sync::Arc<crate::planner::ResidencyPlanner>>,
        batch: &mut HeldForPlacement,
    ) -> Option<HeldForPlacement> {
        let planner = planner?;
        let parked: HashSet<ProcessId> = batch
            .requests
            .iter()
            .filter_map(|request| request.process_id)
            .filter(|&pid| !planner.is_resident(pid))
            .collect();
        if parked.is_empty() {
            return None;
        }
        let (stay, go): (Vec<_>, Vec<_>) = std::mem::take(&mut batch.requests)
            .into_iter()
            .partition(|request| request.process_id.is_some_and(|pid| parked.contains(&pid)));
        batch.requests = go;
        let mut parked = HeldForPlacement {
            chunks: batch.chunks.clone(),
            requests: stay,
            solo: batch.solo,
            funding: batch.funding,
            later: Vec::new(),
            room_after: batch.room_after,
            held_at: batch.held_at,
        };
        let (behind_parked, rest): (Vec<_>, Vec<_>) = std::mem::take(&mut batch.later)
            .into_iter()
            .partition(|item| {
                let pipeline = match item {
                    QueuedItem::Launch(launch) => launch.pipeline_id,
                    QueuedItem::PreLaunchCopy { pipeline_id, .. } => *pipeline_id,
                    _ => None,
                };
                pipeline.is_some_and(|pipeline| parked.holds(pipeline))
            });
        parked.later = behind_parked;
        batch.later = rest;
        Some(parked)
    }

    /// Whether a held batch's fires go again, their marks taken off as they
    /// go ([`crate::planner::ResidencyPlanner::held_fires_go`]): not while a
    /// process of theirs is parked or on its way out. Parked while its fire
    /// was held for room, a process is back before the fire goes again: its
    /// restore is queued as it parks, a waiter the planner serves in its
    /// order.
    fn held_fires_go(
        planner: Option<&std::sync::Arc<crate::planner::ResidencyPlanner>>,
        batch: &mut HeldForPlacement,
    ) -> bool {
        let Some(planner) = planner else {
            return true;
        };
        let pids: Vec<_> = batch
            .requests
            .iter()
            .filter_map(|request| request.process_id)
            .collect();
        let (at, marks): (Vec<_>, Vec<_>) = batch
            .requests
            .iter_mut()
            .enumerate()
            .filter_map(|(at, request)| Some((at, request.room_held.take()?)))
            .unzip();
        match planner.held_fires_go(&pids, marks) {
            Ok(()) => true,
            Err(marks) => {
                for (at, mark) in at.into_iter().zip(marks) {
                    batch.requests[at].room_held = Some(mark);
                }
                false
            }
        }
    }

    pub(super) fn release_held(
        held: &mut Vec<HeldForPlacement>,
        pending: &mut PendingQueue,
        engine_id: EngineId,
    ) -> bool {
        let (mut ready, mut waiting) = (Vec::new(), Vec::<HeldForPlacement>::new());
        let planner = crate::planner::planner_for(0, engine_id);
        for mut batch in std::mem::take(held) {
            // A held fire of a process that failed or left goes no more.
            if let Some(planner) = &planner {
                batch.requests.retain(|request| {
                    let gone = request.room_held.is_some()
                        && request
                            .process_id
                            .is_some_and(|pid| planner.held_fire_owner_gone(pid));
                    if gone && !request.completion.is_settled() {
                        request.completion.reject_unsubmitted(
                            "a fire held for room: its process failed or left before it went again",
                        );
                    }
                    !gone
                });
            }
            // Behind an earlier held fire of a pipeline of its, whatever
            // moved for it.
            let behind = waiting.iter().any(|ahead| {
                batch
                    .requests
                    .iter()
                    .filter_map(|request| request.pipeline_id)
                    .any(|pipeline| ahead.holds(pipeline))
            });
            let short_of_room = batch.room_after.is_some_and(|at| {
                super::LANDED.load(std::sync::atomic::Ordering::Acquire) <= at
                    && batch
                        .held_at
                        .is_none_or(|held| held.elapsed() < super::ROOM_RETRY)
            });
            if behind
                || short_of_room
                || crate::store::shared::refusals_pending(engine_id, &batch.chunks)
            {
                waiting.push(batch);
                continue;
            }
            // The fires of a process parked meanwhile stay held, with their
            // marks, until it is back; the others' go now, never waiting on
            // its restore (which may wait on the room theirs hold). Each
            // set's order holds through the lane's table.
            if let Some(parked) = Self::split_parked(planner.as_ref(), &mut batch) {
                waiting.push(parked);
            }
            if batch.requests.is_empty() && batch.later.is_empty() {
                continue;
            }
            if Self::held_fires_go(planner.as_ref(), &mut batch) {
                ready.push(batch);
            } else {
                waiting.push(batch);
            }
        }
        // A move that found no free chunk below for some of its chunks is a
        // need like any other: the planner is asked for that many free
        // chunks, funded as a bind's room (idle cache, parked state down,
        // residents moved), never a silent wait.
        for batch in waiting.iter_mut().filter(|batch| !batch.funding) {
            let stuck = crate::store::shared::refusals_stuck(engine_id, &batch.chunks);
            let owner = batch.requests.iter().find_map(|request| request.process_id);
            if stuck == 0 {
                continue;
            }
            let Some(owner) = owner else {
                continue;
            };
            let Some(planner) = crate::planner::planner_for(0, engine_id) else {
                continue;
            };
            batch.funding = true;
            tracing::debug!(
                engine_id,
                %owner,
                stuck,
                "scheduler: a refused chunk's move lacks free chunks below: the planner makes them"
            );
            crate::rt::spawn(async move {
                if let Err(error) = planner.wait_bind_room(owner, 1, stuck, 0).await {
                    tracing::warn!(%owner, %error, "scheduler: the room for a refused chunk's move was refused");
                }
                crate::store::shared::ask_walk(engine_id);
            });
        }
        *held = waiting;
        if ready.is_empty() {
            return false;
        }
        let mut items = std::mem::take(&mut pending.items);
        for batch in ready.into_iter().rev() {
            for item in batch.later.into_iter().rev() {
                items.push_front(match item {
                    QueuedItem::Launch(launch) => {
                        let mut request = launch.into_request();
                        request.frame = None;
                        QueuedItem::Launch(QueuedLaunch::new(request))
                    }
                    item => item,
                });
            }
            for mut request in batch.requests.into_iter().rev() {
                request.frame = None;
                let mut launch = QueuedLaunch::new(request);
                launch.solo = batch.solo;
                items.push_front(QueuedItem::Launch(launch));
            }
        }
        pending.replace(items);
        true
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn retire_ready_launches(
        in_flight_launches: &mut VecDeque<PendingLaunchBatch>,
        instances: &mut HashMap<::engine::InstanceId, TrackedInstance>,
        stats: &Arc<SchedulerStats>,
        frame_policy: &mut CohortScheduler,
        held: &mut Vec<HeldForPlacement>,
        refused_once: &mut HashSet<u32>,
        engine_id: EngineId,
    ) -> bool {
        let mut progress = false;
        while let Some(front) = in_flight_launches.front() {
            let launch_failure = match &front.state {
                LaunchState::Posted => break,
                LaunchState::Failed(message) => Some(message.clone()),
                LaunchState::Accepted(_) => None,
            };
            let result = match &front.state {
                LaunchState::Accepted(completion) => {
                    let Some(result) = completion.check() else {
                        break;
                    };
                    Some(result)
                }
                _ => None,
            };
            let mut retired = in_flight_launches.pop_front().expect("front batch exists");
            tracing::debug!(
                target: "pie::launch",
                lanes = retired.requests.len(),
                tokens = retired.total_tokens,
                fire_us = retired.started.elapsed().as_micros() as u64,
                "fire retired"
            );
            tracing::debug!("retire lanes={}", retired.requests.len(),);
            let faulted = launch_failure.is_some() || matches!(result, Some(Err(_)));
            frame_policy.on_frame_retired_wave(retired.wave_slot, &retired.step_lanes, faulted);
            for request in &retired.requests {
                if let Some(instance) = instances.get_mut(&request.instance_id) {
                    instance.in_flight = instance.in_flight.saturating_sub(1);
                }
            }
            if let Some(message) = launch_failure {
                // Refused for where state lies: nothing was read or
                // written. Its state moves down and its fires go again;
                // none fails. Refused again for chunks already moved once,
                // a runtime bug: said loudly, its fires go again one by
                // one, and only one the engine still refuses alone fails.
                if !retired.placement.is_empty() {
                    // Its fires go again by the lanes the refused steps hand
                    // back: the build moved them out of the requests, and a
                    // request fired again without them is a fire with no
                    // lanes. One a refused lane took out of the frame failed
                    // alone already and goes nowhere again.
                    let restored = batch::restore_lanes(
                        &mut retired.requests,
                        std::mem::take(&mut retired.unfired),
                    );
                    let mut again = Vec::with_capacity(retired.requests.len());
                    for (request, back) in retired.requests.into_iter().zip(restored) {
                        if back {
                            // Nothing of it ran: it has not posted, and it
                            // goes again ahead of what its pipeline queued.
                            if let Some(pipeline) = request.pipeline_id {
                                frame_policy.unpost(pipeline, request.logical_fire_id);
                            }
                            again.push(request);
                        } else if !request.completion.is_settled() {
                            debug_assert!(
                                false,
                                "a fire refused for placement came back with no lanes"
                            );
                            tracing::error!(
                                engine_id,
                                "scheduler: a fire refused for placement came back with no \
                                 lanes to fire again by (a runtime bug): it fails"
                            );
                            request.completion.reject_unsubmitted(format!(
                                "direct launch rejected: {message} (its lanes were not handed back)"
                            ));
                        }
                    }
                    retired.requests = again;
                    if retired.requests.is_empty() {
                        progress = true;
                        continue;
                    }
                    let repeat = retired
                        .placement
                        .iter()
                        .all(|chunk| refused_once.contains(chunk));
                    if !repeat || retired.requests.len() > 1 {
                        if repeat {
                            tracing::error!(
                                engine_id,
                                chunks = ?retired.placement,
                                %message,
                                lanes = retired.requests.len(),
                                "scheduler: the engine refused chunks moved down for it already \
                                 (a runtime bug): its fires go again one by one"
                            );
                        }
                        refused_once.extend(retired.placement.iter().copied());
                        crate::store::shared::evacuate_refused(engine_id, &retired.placement);
                        held.push(HeldForPlacement {
                            chunks: retired.placement,
                            requests: retired.requests,
                            solo: repeat,
                            funding: false,
                            later: Vec::new(),
                            room_after: None,
                            held_at: None,
                        });
                        progress = true;
                        continue;
                    }
                    tracing::error!(
                        engine_id,
                        chunks = ?retired.placement,
                        %message,
                        "scheduler: a fire refused alone for chunks moved down for it already \
                         fails (a runtime bug)"
                    );
                }
                // Refused for want of device room with no placement to
                // move: nothing was read or written, so the fires wait and
                // go again rather than fail: at a landing or pages given
                // back (an exit's, an eviction's), or after a short while
                // whatever moved, so a wake that never came holds nothing
                // for good.
                if retired.placement.is_empty() && message.contains("exhausted") {
                    let restored = batch::restore_lanes(
                        &mut retired.requests,
                        std::mem::take(&mut retired.unfired),
                    );
                    let mut again = Vec::with_capacity(retired.requests.len());
                    let planner = crate::planner::planner_for(0, engine_id);
                    for (mut request, back) in retired.requests.into_iter().zip(restored) {
                        if back {
                            // Nothing of it ran: it has not posted, and it
                            // goes again ahead of what its pipeline queued.
                            if let Some(pipeline) = request.pipeline_id {
                                frame_policy.unpost(pipeline, request.logical_fire_id);
                            }
                            // Its process is no victim until it lands: an
                            // eviction would wait on it, and it on the room
                            // the eviction was to give.
                            if request.room_held.is_none()
                                && let (Some(planner), Some(pid)) =
                                    (planner.as_ref(), request.process_id)
                            {
                                request.room_held = Some(planner.fire_held_for_room(pid));
                            }
                            again.push(request);
                        } else if !request.completion.is_settled() {
                            request.completion.reject_unsubmitted(format!(
                                "direct launch rejected: {message} (its lanes were not handed back)"
                            ));
                        }
                    }
                    if !again.is_empty() {
                        tracing::debug!(
                            engine_id,
                            lanes = again.len(),
                            %message,
                            "scheduler: a fire short of device room waits for room"
                        );
                        held.push(HeldForPlacement {
                            chunks: Vec::new(),
                            requests: again,
                            solo: false,
                            funding: true,
                            later: Vec::new(),
                            room_after: Some(
                                super::LANDED.load(std::sync::atomic::Ordering::Acquire),
                            ),
                            held_at: Some(Instant::now()),
                        });
                    }
                    progress = true;
                    continue;
                }
                let message = format!("direct launch rejected: {message}");
                for request in &retired.requests {
                    request.completion.reject_unsubmitted(message.clone());
                }
                progress = true;
                continue;
            }
            let result = result.expect("accepted batch carries a settled result");
            match result {
                Ok(()) => {
                    super::LANDED.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                    for request in &retired.requests {
                        request.completion.mark_native_retired();
                    }
                    // A fire its step resolved as it landed is resolved.
                    crate::engine::completion::settle_batched(|| {
                        for request in retired
                            .requests
                            .iter()
                            .filter(|r| !r.completion.is_settled())
                        {
                            request.completion.resolve_landed("frame settle");
                        }
                    });
                    stats::record_fire_stats(
                        stats,
                        retired.started.elapsed(),
                        retired.batch_size,
                        retired.total_tokens,
                    )
                }

                Err(err) => {
                    tracing::warn!(?err, "direct launch completion closed before callback");
                    for request in &retired.requests {
                        request.completion.reject(format!(
                            "direct launch batch callback closed before terminal settlement: {err:#}"
                        ));
                        if let Some(instance) = instances.get(&request.instance_id) {
                            instance.wait_slots.close();
                        }
                    }
                }
            }
            progress = true;
        }
        progress
    }

    pub(super) fn retire_ready_control(
        in_flight_control: &mut InFlightControls,
        queue: &mut PendingQueue,
    ) -> bool {
        let mut retired = false;
        let mut index = 0;
        while index < in_flight_control.settling.len() {
            let ready = match &in_flight_control.settling[index].state {
                ControlSlotState::Posted { .. } => None,
                ControlSlotState::Ready(completion) => completion.check(),
            };
            let Some(result) = ready else {
                index += 1;
                continue;
            };
            let pending = in_flight_control.settling.remove(index);
            let operation = pending.operation;
            if let Some(tracked) = pending.tracked_completion.as_ref() {
                tracked.resolve(&result);
            }
            if let Err(ref err) = result {
                tracing::warn!(
                    ?err,
                    operation,
                    "direct control completion closed before callback"
                );
                if let Some(logical) = pending.logical_completion.as_ref() {
                    logical.reject_unsubmitted(format!("pre-launch {operation} failed: {err:#}"));
                }
            } else if let Some(logical) = pending.logical_completion.as_ref()
                && logical.cancel_requested()
            {
                queue.retain(|item| match item {
                    QueuedItem::Launch(launch) => !launch.completion.same_request(logical),
                    QueuedItem::PreLaunchCopy {
                        logical_completion, ..
                    } => !logical_completion.same_request(logical),
                    _ => true,
                });
                if !logical.is_settled() {
                    logical.reject_unsubmitted("logical fire cancelled during pre-launch copy");
                }
            }
            retired = true;
        }
        retired
    }

    pub(super) fn accept_launch_reply(
        batch: &mut PendingLaunchBatch,
        instances: &mut HashMap<::engine::InstanceId, TrackedInstance>,
        result: LaunchResult,
    ) {
        match result {
            Ok(completion) => {
                for request in &batch.requests {
                    if let Some(instance) = instances.get_mut(&request.instance_id) {
                        let epoch = instance.next_target_epoch;
                        request.completion.commit_target_epoch(epoch);
                        instance.next_target_epoch = epoch + 1;
                    }
                }
                batch.state = LaunchState::Accepted(completion);
            }
            Err(refusal) => {
                batch.state = LaunchState::Failed(refusal.message);
                batch.placement = refusal.placement;
                batch.unfired = refusal.unfired;
            }
        }
    }

    pub(super) fn apply_lane_reply(
        reply: LaneReply,
        in_flight_launches: &mut VecDeque<PendingLaunchBatch>,
        instances: &mut HashMap<::engine::InstanceId, TrackedInstance>,
        in_flight_control: &mut InFlightControls,
        frame_policy: &mut CohortScheduler,
        rollback_tx: &SchedTx,
        engine_id: EngineId,
    ) {
        match reply {
            LaneReply::Launch(result) => {
                let batch = in_flight_launches
                    .iter_mut()
                    .find(|batch| matches!(batch.state, LaunchState::Posted))
                    .expect("a launch answer arrives only while its batch is posted");
                Self::accept_launch_reply(batch, instances, result);
            }
            LaneReply::Control { id, commit } => Self::apply_control_commit(
                id,
                commit,
                in_flight_control,
                instances,
                frame_policy,
                rollback_tx,
                engine_id,
            ),
        }
    }

    pub(super) fn apply_control_commit(
        id: u64,
        commit: LaneCommit,
        in_flight_control: &mut InFlightControls,
        instances: &mut HashMap<::engine::InstanceId, TrackedInstance>,
        frame_policy: &mut CohortScheduler,
        rollback_tx: &SchedTx,
        engine_id: EngineId,
    ) {
        match commit {
            LaneCommit::None => {}
            LaneCommit::BindFinished { pipeline_id, waits } => {
                frame_policy.on_bind_completed(pipeline_id);
                // Waiting for room, its process submits nothing until the
                // bind lands: its lanes go out of the frame, as a
                // suspension's do, and come back with its next submit.
                if waits && let Some(pid) = pipeline_id {
                    frame_policy.on_owner_waits(pid);
                }
            }
            LaneCommit::BindInstance {
                pipeline_id,
                bound,
                respond:
                    BindRespond {
                        registered,
                        program_id,
                        response,
                    },
            } => {
                frame_policy.on_bind_completed(pipeline_id);
                // Bound: whatever wait its refusals marked it blocked for
                // has ended.
                if let Some(pid) = pipeline_id {
                    frame_policy.on_owner_unblocked(pid);
                }
                if instances.contains_key(&bound.instance_id) {
                    tracing::error!(
                        instance_id = bound.instance_id.0,
                        "bind committed an already-bound instance id"
                    );
                    let error = anyhow!("instance {} is already bound", bound.instance_id);
                    let _ = response.send(Err(error));
                    return;
                }
                let instance_id = bound.instance_id;
                instances.insert(instance_id, TrackedInstance::from_bound(&bound));
                if let Err(Ok((registered, _, bound))) =
                    response.send(Ok((registered, program_id, bound)))
                {
                    tracing::warn!(
                        operation = "register_channels_bind",
                        instance_id = bound.instance_id.0,
                        channel_count = registered.len(),
                        "scheduler cancellation rollback enqueued bound instance and channels"
                    );
                    Lane::release_registered_channel_wait_slots(&registered);
                    let instance_id = bound.instance_id;
                    if rollback_tx
                        .send(SchedulerItem::CloseInstance {
                            id: instance_id,
                            pacing_wait_id: bound.pacing_wait_id,
                        })
                        .is_err()
                    {
                        tracing::error!(
                            operation = "register_channels_bind",
                            instance_id = instance_id.0,
                            "scheduler cancellation rollback close_instance enqueue failed"
                        );
                    }
                    for channel in registered {
                        let channel_id = channel.binding.channel_id;
                        if rollback_tx
                            .send(SchedulerItem::CloseChannel { id: channel_id })
                            .is_err()
                        {
                            tracing::error!(
                                operation = "register_channels_bind",
                                channel_id = channel_id.0,
                                "scheduler cancellation rollback close_channel enqueue failed"
                            );
                        }
                    }
                }
            }
            LaneCommit::CloseInstance { id } => {
                if let Some(instance) = instances.remove(&id) {
                    instance.close_wait_slots();
                }
                // The lane dropped the instance's count; the guest term is
                // built here, off the lane and outside the pool's lock.
                if let Some(shared) =
                    crate::store::registry::try_get(0, engine_id).and_then(|stores| stores.shared)
                {
                    crate::store::shared::programs::fit_fire(&shared);
                }
            }
            LaneCommit::AsyncControl { result } => {
                let Some(index) = in_flight_control.position_posted(id) else {
                    tracing::error!(
                        id,
                        "lane async-control reply without a matching control slot"
                    );
                    return;
                };
                match result {
                    Ok(completion) => {
                        in_flight_control.settling[index].state =
                            ControlSlotState::Ready(completion);
                    }
                    // Refused on the lane (or the lane dropped it): what
                    // waits on the copy is told now, never left waiting on
                    // a completion that cannot come (a residency move held
                    // its items moving for good).
                    Err(error) => {
                        let pending = in_flight_control.settling.remove(index);
                        if let Some(tracked) = pending.tracked_completion.as_ref() {
                            tracked.resolve(&Err(anyhow!("{error}")));
                        }
                        if let Some(logical) = pending.logical_completion.as_ref() {
                            logical.reject_unsubmitted(format!(
                                "pre-launch {} failed: {error}",
                                pending.operation
                            ));
                        }
                    }
                }
            }
        }
    }
}
