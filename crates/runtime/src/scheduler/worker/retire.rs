//! What the scheduler takes back: held launches released, launches and
//! control items retired as their completions settle, and replies applied.

use super::*;

/// A launch with the copies of its pipeline queued just before it: its
/// pipeline, its fire, and the items, released together.
type Unit = (Option<ProcessId>, Option<u64>, Vec<QueuedItem>);

impl BatchScheduler {
    /// Takes out of `pending` what the pipelines of held fires queued behind
    /// them, launches and the copies that fill what they read, and the
    /// launches of a kv set a held fire names with a higher id than it
    /// (another pipeline's of the set): posted ahead of the held fires,
    /// they would read what those have not written. A launch taken so takes
    /// its pipeline's copies queued just before it, and its pipeline's
    /// later ones follow it. Each launch of a process taken there holds a
    /// [`crate::planner::FireBehindHeld`] while it waits.
    pub(super) fn hold_behind(
        held: &mut [HeldForPlacement],
        pending: &mut PendingQueue,
        engine_id: EngineId,
    ) {
        if held.is_empty() {
            return;
        }
        let holder = |held: &[HeldForPlacement], item: &QueuedItem| match item {
            QueuedItem::Launch(launch) => held
                .iter()
                .rposition(|batch| batch.holds_before(&launch.request)),
            QueuedItem::PreLaunchCopy {
                pipeline_id: Some(pipeline),
                ..
            } => held
                .iter()
                .rposition(|batch| batch.holds(*pipeline) || batch.holds_later(*pipeline)),
            _ => None,
        };
        if !pending.iter().any(|item| holder(held, item).is_some()) {
            return;
        }
        let mut kept: VecDeque<QueuedItem> = VecDeque::with_capacity(pending.len());
        for item in std::mem::take(&mut pending.items) {
            match holder(held, &item) {
                Some(at) => {
                    let mut item = item;
                    if let QueuedItem::Launch(launch) = &mut item {
                        if let Some(pipeline) = launch.pipeline_id {
                            let mut copies = Vec::new();
                            while let Some(QueuedItem::PreLaunchCopy {
                                pipeline_id: Some(theirs),
                                ..
                            }) = kept.back()
                                && *theirs == pipeline
                            {
                                copies.push(kept.pop_back().expect("a copy stands last"));
                            }
                            held[at].later.extend(copies.into_iter().rev());
                        }
                        // One that holds its token of room already is
                        // counted by it, unless that goes below.
                        let away = held[at].away;
                        if launch.behind_held.is_none()
                            && (launch.room_held.is_none() || away)
                            && let Some(pid) = launch.process_id
                            && let Some(planner) = crate::planner::planner_for(0, engine_id)
                        {
                            launch.request.behind_held = Some(planner.fire_behind_held(pid));
                        }
                        // Behind fires given back, it gives its lease back
                        // too: their process's eviction waits on it no more
                        // than on theirs.
                        if away {
                            if let Some(back) = &launch.give_back {
                                back.give();
                            }
                            launch.request.room_held = None;
                            launch.request.held_since = None;
                        }
                    }
                    held[at].later.push(item);
                }
                None => kept.push_back(item),
            }
        }
        pending.replace(kept);
    }

    /// Takes `pid`'s fires held for room out of their batches, and what
    /// its pipelines queued behind them, each pipeline's in its order,
    /// into a batch of their own that goes again only once their leases are
    /// granted again ([`Self::retake_given_back`]); their leases and touches
    /// are given back and their room tokens dropped before it answers.
    /// Other processes' fires stay where they were. How many launches it
    /// took: none where none of `pid`'s is held, where one of those it
    /// would take has nothing to give back with, or while a copy ahead of
    /// them is on the card; those stay held as they were.
    pub(super) fn give_back_held(
        held: &mut Vec<HeldForPlacement>,
        controls: &InFlightControls,
        pid: ProcessId,
        engine_id: EngineId,
    ) -> usize {
        let mine = |request: &PendingRequest| request.process_id == Some(pid);
        // Its pipelines: those of its held fires, and those of its launches
        // waiting behind any (another pipeline of its on a set of a held
        // fire's waits by set, not by pipeline): each goes with its copies
        // and whatever follows it in its pipeline.
        let pipelines: HashSet<ProcessId> = held
            .iter()
            .filter(|batch| !batch.away)
            .flat_map(|batch| {
                let later = batch.later.iter().filter_map(|item| match item {
                    QueuedItem::Launch(launch) => Some(&*launch.request),
                    _ => None,
                });
                batch.requests.iter().map(|request| &**request).chain(later)
            })
            .filter(|request| mine(request))
            .filter_map(|request| request.pipeline_id)
            .collect();
        let behind = |item: &QueuedItem| {
            match item {
                QueuedItem::Launch(launch) => launch.pipeline_id,
                QueuedItem::PreLaunchCopy { pipeline_id, .. } => *pipeline_id,
                _ => None,
            }
            .is_some_and(|pipeline| pipelines.contains(&pipeline))
        };
        let mut any = false;
        let mut givable = true;
        for batch in held.iter().filter(|batch| !batch.away) {
            for request in batch.requests.iter().filter(|request| mine(request)) {
                any = true;
                givable &= request.give_back.is_some();
            }
            for item in batch.later.iter().filter(|item| behind(item)) {
                if let QueuedItem::Launch(launch) = item
                    && mine(launch)
                {
                    givable &= launch.give_back.is_some();
                }
            }
        }
        // A copy of its pipelines' posted ahead of a fire may still be
        // writing the pages the fire reads: they are not given up under it.
        // It settles shortly, and the planner asks again.
        let copying = controls.settling.iter().any(|control| {
            control.prelaunch
                && (control.process_id == Some(pid)
                    || control
                        .pipeline_id
                        .is_some_and(|pipeline| pipelines.contains(&pipeline)))
        });
        if !any || !givable || copying {
            return 0;
        }
        let (mut requests, mut later) = (Vec::new(), Vec::new());
        // Fires cut to go one by one (refused for the rung together) go
        // again so, back from away.
        let mut solo = false;
        for batch in held.iter_mut().filter(|batch| !batch.away) {
            let (taken, kept): (Vec<_>, Vec<_>) = std::mem::take(&mut batch.requests)
                .into_iter()
                .partition(|request| mine(request));
            solo |= batch.solo && !taken.is_empty();
            batch.requests = kept;
            requests.extend::<Vec<_>>(taken);
            let (taken, kept) = std::mem::take(&mut batch.later)
                .into_iter()
                .partition(|item| behind(item));
            batch.later = kept;
            later.extend::<Vec<_>>(taken);
        }
        held.retain(|batch| !(batch.requests.is_empty() && batch.later.is_empty()));
        // A pipeline's fires were held in the order they went.
        requests.sort_by_key(|request| request.logical_fire_id);
        let planner = crate::planner::planner_for(0, engine_id);
        let mut taken = requests.len();
        for item in &mut later {
            if let QueuedItem::Launch(launch) = item {
                taken += 1;
                if let Some(back) = &launch.give_back {
                    back.give();
                }
                if launch.behind_held.is_none()
                    && let (Some(planner), Some(of)) = (&planner, launch.process_id)
                {
                    launch.request.behind_held = Some(planner.fire_behind_held(of));
                }
                // One sent back behind another with its token of room
                // gives it up as the held ones do, once its other is taken.
                launch.request.room_held = None;
                launch.request.held_since = None;
            }
        }
        // Away, they move no more than fires behind a held one: each takes
        // its token before its token of room goes, so its process never
        // reads as firing between.
        for request in &mut requests {
            if request.behind_held.is_none()
                && let Some(planner) = &planner
            {
                request.behind_held = Some(planner.fire_behind_held(pid));
            }
            request.room_held = None;
            request.held_since = None;
            if let Some(back) = &request.give_back {
                back.give();
            }
        }
        held.push(HeldForPlacement {
            chunks: Vec::new(),
            requests,
            solo,
            // Its room is its process's restore's to find.
            funding: true,
            later,
            room_after: None,
            held_at: Some(Instant::now()),
            for_room: false,
            away: true,
        });
        taken
    }

    /// `pid`'s fires given back go again where their leases are granted
    /// again: its sets unfenced, it resident, whether restored or never
    /// moved (its eviction taken back or failed). Whether any went.
    pub(super) fn retake_given_back(held: &mut [HeldForPlacement], pid: ProcessId) -> bool {
        let mut went = false;
        for batch in held.iter_mut().filter(|batch| {
            batch.away
                && batch
                    .requests
                    .iter()
                    .any(|request| request.process_id == Some(pid))
        }) {
            went |= Self::retake_batch(batch);
        }
        went
    }

    /// Every lease of a batch given back taken again, or none.
    fn retake_batch(batch: &mut HeldForPlacement) -> bool {
        let backs: Vec<&Arc<crate::scheduler::FireGiveBack>> = batch
            .requests
            .iter()
            .filter_map(|request| request.give_back.as_ref())
            .chain(batch.later.iter().filter_map(|item| match item {
                QueuedItem::Launch(launch) => launch.give_back.as_ref(),
                _ => None,
            }))
            .collect();
        for (at, back) in backs.iter().enumerate() {
            if back.retake().is_err() {
                for taken in &backs[..at] {
                    taken.give();
                }
                batch.held_at = Some(Instant::now());
                return false;
            }
        }
        // Its tokens go as its fires are posted.
        batch.away = false;
        batch.funding = false;
        batch.room_after = None;
        batch.held_at = None;
        true
    }

    /// Fires held of a process (or a pipeline) that has ended leave their
    /// batches, and what they queued behind them: each fails unfired, its
    /// completion settled, so the ended process's teardown, which waits for
    /// every fire of its pipelines, gives its leases back. A batch that
    /// keeps others' fires goes again at once (the room may be there now);
    /// one left empty goes. Whatever is already posted to the card is
    /// waited for as before.
    pub(super) fn reject_ended_held(
        held: &mut Vec<HeldForPlacement>,
        ended: &HashSet<ProcessId>,
    ) -> bool {
        if ended.is_empty() || held.is_empty() {
            return false;
        }
        let gone = |process: Option<ProcessId>, pipeline: Option<ProcessId>| {
            [process, pipeline]
                .into_iter()
                .flatten()
                .any(|pid| ended.contains(&pid))
        };
        const WHY: &str = "process left while its fire was held";
        let mut moved = false;
        for batch in held.iter_mut() {
            let before = batch.requests.len() + batch.later.len();
            batch.requests.retain(|request| {
                let keep = !gone(request.process_id, request.pipeline_id);
                if !keep {
                    if let Some(back) = &request.give_back {
                        back.unpark_to_fail();
                    }
                    request.completion.reject_unsubmitted(WHY);
                }
                keep
            });
            batch.later.retain(|item| {
                let keep = match item {
                    QueuedItem::Launch(launch) => !gone(launch.process_id, launch.pipeline_id),
                    QueuedItem::PreLaunchCopy {
                        process_id,
                        pipeline_id,
                        ..
                    } => !gone(*process_id, *pipeline_id),
                    _ => true,
                };
                if !keep {
                    match item {
                        QueuedItem::Launch(launch) => {
                            if let Some(back) = &launch.give_back {
                                back.unpark_to_fail();
                            }
                            launch.completion.reject_unsubmitted(WHY);
                        }
                        QueuedItem::PreLaunchCopy {
                            logical_completion, ..
                        } => logical_completion.reject_unsubmitted(WHY),
                        _ => {}
                    }
                }
                keep
            });
            if batch.requests.len() + batch.later.len() < before {
                moved = true;
                batch.room_after = None;
                batch.held_at = None;
            }
        }
        // A batch whose own fires all left hands what others queued behind
        // them back to the order: `release_held` posts them.
        held.retain(|batch| !(batch.requests.is_empty() && batch.later.is_empty()));
        moved
    }

    /// Fires the lane sent back behind fires of their kv sets sent back
    /// before: those `behind` names wait behind them, in a batch of their
    /// own, after every batch held before it; the others go again at
    /// once, by the next release, ahead of what their pipelines queued.
    /// No room is waited for either way. Those that wait hold a
    /// [`crate::planner::FireBehindHeld`] each (one held for room already
    /// is counted by that), or their process reads as firing and gives way
    /// late.
    #[allow(
        clippy::vec_box,
        reason = "the requests go into `HeldForPlacement::requests` as they come"
    )]
    pub(super) fn hold_sent_back(
        held: &mut Vec<HeldForPlacement>,
        requests: Vec<Box<PendingRequest>>,
        behind: &[u64],
        engine_id: EngineId,
    ) {
        let (mut wait, go): (Vec<_>, Vec<_>) = requests
            .into_iter()
            .partition(|request| behind.contains(&request.logical_fire_id));
        if let Some(planner) = crate::planner::planner_for(0, engine_id) {
            for request in &mut wait {
                if request.behind_held.is_none()
                    && request.room_held.is_none()
                    && let Some(pid) = request.process_id
                {
                    request.behind_held = Some(planner.fire_behind_held(pid));
                }
            }
        }
        for requests in [go, wait] {
            if !requests.is_empty() {
                held.push(HeldForPlacement {
                    chunks: Vec::new(),
                    requests,
                    solo: false,
                    funding: true,
                    later: Vec::new(),
                    room_after: None,
                    held_at: None,
                    away: false,
                    // Not held for room: never cut, never timed.
                    for_room: false,
                });
            }
        }
    }

    /// Fires held for a refused chunk's move whose state has moved go
    /// again, ahead of what is queued, as fires of their own (no frame):
    /// their frame went when they were first sent.
    ///
    /// `flying_since`: when the oldest of the engine's launches in flight
    /// went.
    pub(super) fn release_held(
        held: &mut Vec<HeldForPlacement>,
        pending: &mut PendingQueue,
        engine_id: EngineId,
        flying_since: Option<Instant>,
    ) -> bool {
        let (mut ready, mut waiting) = (Vec::new(), Vec::<HeldForPlacement>::new());
        let asking = crate::store::vm::tracker(engine_id).is_some_and(|tracker| tracker.asking());
        for mut batch in std::mem::take(held) {
            if cut_for_room(&batch, flying_since, asking) {
                tracing::debug!(
                    engine_id,
                    lanes = batch.requests.len(),
                    "scheduler: fires refused together for room that stands go again one by one"
                );
                batch.solo = true;
                batch.room_after = None;
                batch.held_at = None;
            }
            // Given back, it goes once its leases are granted again: told
            // by its process's resume, else looked at as any held fire.
            if batch.away
                && !batch
                    .held_at
                    .is_none_or(|held| held.elapsed() >= super::ROOM_RETRY)
            {
                waiting.push(batch);
                continue;
            }
            if batch.away && !Self::retake_batch(&mut batch) {
                waiting.push(batch);
                continue;
            }
            // Behind an earlier fire of a pipeline or a kv set of its that
            // still waits, held or behind a held one, whatever moved for it.
            let behind = waiting.iter().any(|ahead| {
                batch
                    .requests
                    .iter()
                    .any(|request| ahead.holds_earlier(request))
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
            } else {
                ready.push(batch);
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
        if ready.is_empty() {
            *held = waiting;
            return false;
        }
        let mut released = Vec::new();
        for batch in ready {
            for mut request in batch.requests {
                request.frame = None;
                let mut launch = QueuedLaunch::new(request);
                launch.solo = batch.solo;
                released.push(QueuedItem::Launch(launch));
            }
            for item in batch.later {
                released.push(match item {
                    QueuedItem::Launch(launch) => {
                        // Its token goes with it while it may be sent back
                        // behind a fire still held, and is dropped as it
                        // goes on.
                        let mut request = launch.into_request();
                        request.frame = None;
                        QueuedItem::Launch(QueuedLaunch::new(request))
                    }
                    item => item,
                });
            }
        }
        let mut released = Self::in_pipeline_order(released, &mut waiting);
        for item in &mut released {
            if let QueuedItem::Launch(launch) = item {
                launch.request.behind_held = None;
            }
        }
        // What went back behind a fire still held waits there as what
        // `hold_behind` takes: a launch of a process holds its token, a held
        // fire sent back with the rest too, or its process reads as firing;
        // one that holds its token of room already is counted by it, unless
        // it went back behind fires given back: then, as they did, it takes
        // its token before its token of room goes, and gives its lease back,
        // or their process's eviction waits on it.
        let planner = crate::planner::planner_for(0, engine_id);
        for batch in &mut waiting {
            let away = batch.away;
            for launch in batch.later.iter_mut().filter_map(|item| match item {
                QueuedItem::Launch(launch) => Some(launch),
                _ => None,
            }) {
                if launch.behind_held.is_none()
                    && (launch.room_held.is_none() || away)
                    && let (Some(planner), Some(pid)) = (&planner, launch.process_id)
                {
                    launch.request.behind_held = Some(planner.fire_behind_held(pid));
                }
                if away {
                    if let Some(back) = &launch.give_back {
                        back.give();
                    }
                    launch.request.room_held = None;
                    launch.request.held_since = None;
                }
            }
        }
        debug_assert!(
            {
                let mut last: HashMap<ProcessId, u64> = HashMap::new();
                released.iter().all(|item| match item {
                    QueuedItem::Launch(launch) => launch.pipeline_id.is_none_or(|pipeline| {
                        let fire = launch.request.logical_fire_id;
                        last.insert(pipeline, fire).is_none_or(|ahead| ahead < fire)
                    }),
                    _ => true,
                })
            },
            "a held launch released behind a later one of its pipeline"
        );
        *held = waiting;
        if released.is_empty() {
            return false;
        }
        let mut items = std::mem::take(&mut pending.items);
        for item in released.into_iter().rev() {
            items.push_front(item);
        }
        pending.replace(items);
        true
    }

    /// What held batches release, in each pipeline's order: no launch or
    /// copy of a pipeline goes while an earlier fire of it is still held.
    /// The batches went by when each was held, and a batch carries fires
    /// of several pipelines: one held after another can carry an earlier
    /// fire of a pipeline than the launches the other holds behind it
    /// (fire 5090 of one batch, 5093 queued behind the other's 5088), or
    /// each an earlier fire of the other's pipeline. So the launches are
    /// put in the order their fires were made, over every pipeline, each
    /// copy before the launch after it it fills for; and those behind an
    /// earlier fire of their pipeline or of a kv set of theirs still
    /// waiting go back, behind it, with what follows them in their
    /// pipeline. Ordered by pipeline alone, a fire of a set released in a
    /// batch before another's earlier fire of it would go ahead of it, and
    /// one asked before a lower one of its set went back would go ahead of
    /// that. A batch's `later` carries another pipeline's fire on a set of
    /// a batch still held (812 of one pipeline on S behind 811 of it, with
    /// 810 of another on S held): released with 811, it would reach the set
    /// before 810.
    fn in_pipeline_order(
        released: Vec<QueuedItem>,
        waiting: &mut [HeldForPlacement],
    ) -> Vec<QueuedItem> {
        let pipeline_of = |item: &QueuedItem| match item {
            QueuedItem::Launch(launch) => launch.pipeline_id,
            QueuedItem::PreLaunchCopy { pipeline_id, .. } => *pipeline_id,
            _ => None,
        };
        let fire_of = |item: &QueuedItem| match item {
            QueuedItem::Launch(launch) => Some(launch.request.logical_fire_id),
            _ => None,
        };
        // Each launch with the copies of its pipeline queued just before
        // it: one unit, kept together.
        let mut units: Vec<Unit> = Vec::new();
        let mut copies: HashMap<ProcessId, Vec<QueuedItem>> = HashMap::new();
        for item in released {
            let pipeline = pipeline_of(&item);
            match (pipeline, fire_of(&item)) {
                (Some(pipeline), None) => copies.entry(pipeline).or_default().push(item),
                (pipeline, fire) => {
                    let mut unit = pipeline
                        .and_then(|pipeline| copies.remove(&pipeline))
                        .unwrap_or_default();
                    unit.push(item);
                    units.push((pipeline, fire, unit));
                }
            }
        }
        for (pipeline, rest) in copies {
            units.push((Some(pipeline), None, rest));
        }
        // Each launch in the order the fires were made, over every
        // pipeline: a unit is asked once those of lower ids are placed,
        // gone or gone back, and only lower ids hold it back, so one pass
        // places all. Copies of no launch stand last, as they came.
        units.sort_by_key(|(_, fire, _)| (fire.is_none(), *fire));
        let mut go = Vec::new();
        for (pipeline, fire, unit) in units {
            let request = unit.iter().rev().find_map(|item| match item {
                QueuedItem::Launch(launch) => Some(&*launch.request),
                _ => None,
            });
            // The last still waiting that holds an earlier fire of its
            // pipeline or of a set of its.
            let holder = request.and_then(|request| {
                waiting
                    .iter()
                    .rposition(|batch| batch.holds_earlier(request))
            });
            let holds_pipeline = |batch: &HeldForPlacement, pipeline: ProcessId| {
                batch.holds(pipeline) || batch.holds_later(pipeline)
            };
            // Copies of no launch go behind what of their pipeline waits.
            let behind = holder.is_some()
                || (fire.is_none()
                    && pipeline.is_some_and(|pipeline| {
                        waiting.iter().any(|batch| holds_pipeline(batch, pipeline))
                    }));
            if !behind {
                go.extend(unit);
                continue;
            }
            let at = holder
                .or_else(|| {
                    let pipeline = pipeline?;
                    waiting
                        .iter()
                        .rposition(|batch| holds_pipeline(batch, pipeline))
                })
                .expect("a unit held back is held by a batch");
            waiting[at].later.extend(unit);
        }
        go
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
                // Sent back by the lane behind a fire of their kv sets sent
                // back before: nothing ran, and no room was asked for. The
                // fires it names wait behind that fire in the held queue;
                // the frame's other fires go again at once, ahead of what
                // their pipelines queued. Neither holds a token of room, nor
                // starts a clock, a cut or a give-way.
                if !retired.behind.is_empty() {
                    let restored = batch::restore_lanes(
                        &mut retired.requests,
                        std::mem::take(&mut retired.unfired),
                    );
                    let mut again = Vec::with_capacity(retired.requests.len());
                    for (request, back) in retired.requests.into_iter().zip(restored) {
                        if !back {
                            if !request.completion.is_settled() {
                                request.completion.reject_unsubmitted(format!(
                                    "direct launch rejected: {message} (its lanes were not \
                                     handed back)"
                                ));
                            }
                            continue;
                        }
                        if let Some(pipeline) = request.pipeline_id {
                            frame_policy.unpost(pipeline, request.logical_fire_id);
                        }
                        again.push(request);
                    }
                    tracing::debug!(
                        engine_id,
                        lanes = again.len(),
                        behind = retired.behind.len(),
                        %message,
                        "scheduler: fires sent back behind a fire of their set sent back before"
                    );
                    Self::hold_sent_back(held, again, &retired.behind, engine_id);
                    progress = true;
                    continue;
                }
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
                            for_room: false,
                            away: false,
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
                    // How many fires the engine was handed together.
                    let fired = retired.requests.len();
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
                                // Counted by its token of room now.
                                request.behind_held = None;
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
                        let cut = refused_only_the_rung(fired, &message);
                        let now = Instant::now();
                        // The planner hears each refusal as the engine said
                        // it, one fire's own only where it went alone.
                        let alone = fired == 1;
                        // Refused the pool's room alone, a fire goes alone
                        // until it lands: riding with others it would be
                        // refused with them, which is no fire's own, and its
                        // refusal alone would not stand.
                        let alone_for_room = alone && short_of_the_pool(&message);
                        for request in &mut again {
                            request.held_since.get_or_insert(now);
                            if let Some(room_held) = &request.room_held {
                                room_held.refused(alone, &message);
                            }
                        }
                        held.push(HeldForPlacement {
                            chunks: Vec::new(),
                            for_room: !cut && refused_the_pool(fired, &message),
                            requests: again,
                            solo: cut || alone_for_room,
                            funding: true,
                            later: Vec::new(),
                            room_after: (!cut)
                                .then(|| super::LANDED.load(std::sync::atomic::Ordering::Acquire)),
                            held_at: (!cut).then_some(now),
                            away: false,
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
                        if let Some(pipeline) = request.pipeline_id {
                            frame_policy.landed(pipeline, request.logical_fire_id);
                        }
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
                batch.behind = refusal.behind;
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

/// Whether `lanes` fires refused for room together were refused only the
/// wider activation rung their rows ask together
/// ([`engine::error::FIRE_RUNG`]): each fits the rung standing alone, on the
/// room it holds already (what the flush placed before its rung stands), so
/// they go again at once, one by one, rather than wait for the room the
/// rung lacks. One fire past the standing rung alone waits for room as any.
pub(super) fn refused_only_the_rung(lanes: usize, message: &str) -> bool {
    lanes > 1 && message.contains(&format!("{} exhausted", engine::error::FIRE_RUNG))
}

/// Whether `lanes` fires refused together were refused the pool's own
/// room, its chunks or its kv pages: what one of them lacks may be what
/// another holds, or what none can have, so where the room stands still
/// they go again one by one ([`BatchScheduler::release_held`]).
pub(super) fn refused_the_pool(lanes: usize, message: &str) -> bool {
    lanes > 1 && short_of_the_pool(message)
}

/// Whether the engine's word names the pool's own room: its chunks, a
/// contiguous run of them (a wider rung's move), or its kv pages. The
/// weights' chunks are claimed apart from any fire.
fn short_of_the_pool(message: &str) -> bool {
    message
        .split(" exhausted: wanted ")
        .next()
        .and_then(|what| what.rsplit([' ', ':']).next())
        .is_some_and(|what| ["chunks", "contiguous_chunks", "kv_pages"].contains(&what))
}

/// Whether a batch refused for the pool's room goes again cut: its fires
/// are refused for room since [`crate::planner::HELD_WHILE`], landings or
/// not (room that moves and never suffices), a step in flight too; or none
/// landed and nothing was given back since it was held,
/// [`super::ROOM_RETRY`] ago, and nothing of the engine is in flight that
/// went before its refusal: a long step whose landing may give the room
/// keeps the batch whole only up to [`crate::planner::HELD_WHILE`], then it
/// goes cut all the same, once (each fire refused alone after stays alone).
/// Never while the device is asked
/// again for the segments it refused: its answer may give the room. That
/// ask is a pool op of this engine's own lane, answered as it returns, a
/// refusal or an error too (`planner::pool`'s `back_more`), so it stands
/// no longer than the lane's other work.
pub(super) fn cut_for_room(
    batch: &HeldForPlacement,
    flying_since: Option<Instant>,
    asking: bool,
) -> bool {
    if !batch.for_room || batch.solo || batch.requests.len() < 2 || asking {
        return false;
    }
    let long = batch
        .requests
        .iter()
        .filter_map(|request| request.held_since)
        .min()
        .is_some_and(|since| since.elapsed() >= crate::planner::HELD_WHILE);
    let still = batch
        .room_after
        .is_some_and(|at| super::LANDED.load(std::sync::atomic::Ordering::Acquire) <= at)
        && batch.held_at.is_some_and(|held| {
            held.elapsed() >= super::ROOM_RETRY && flying_since.is_none_or(|sent| sent > held)
        });
    long || still
}
