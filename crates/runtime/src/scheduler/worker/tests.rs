use super::*;
use ::engine::Engine;

mod cancelled_launch;

struct PanickingEngine;

impl ::engine::Engine for PanickingEngine {
    fn committed_covers(&self) -> &'static [&'static str] {
        &[]
    }

    fn measured_at_load(&self) -> Vec<String> {
        Vec::new()
    }

    fn skips_measuring(&self) -> bool {
        false
    }

    fn kind(&self) -> &'static str {
        "panicking"
    }

    fn load(&mut self, _request: engine::LoadRequest) -> engine::Result<engine::Loaded> {
        Err(engine::Error::Load("no model".into()))
    }

    fn submit(&mut self, _frame: &engine::FrameSubmission) -> engine::Result<engine::FrameTicket> {
        panic!("the shape of an interpreter reading lane zero of an empty cell");
    }

    fn settle_frame(&mut self, _ticket: &mut ::engine::FrameTicket) -> ::engine::Result<()> {
        Ok(())
    }

    fn programs(&mut self) -> Option<&mut dyn ::engine::Programs> {
        Some(self)
    }

    fn programs_ref(&self) -> Option<&dyn ::engine::Programs> {
        Some(self)
    }

    fn pool(&mut self) -> Option<&mut dyn ::engine::Pool> {
        Some(self)
    }

    fn tiers(&mut self) -> Option<&mut dyn ::engine::Tiers> {
        Some(self)
    }
}

impl ::engine::Programs for PanickingEngine {
    fn prepare(
        &mut self,
        _registration: &::engine::program::ProgramRegistration,
    ) -> ::engine::Result<::engine::ProgramCompile> {
        Err(::engine::Error::unsupported(self.kind(), "prepare_program"))
    }

    fn finish(&mut self, _prepared: ::engine::Prepared) -> ::engine::Result<::engine::ProgramId> {
        Err(::engine::Error::unsupported(self.kind(), "finish_program"))
    }

    fn close_program(&mut self, _program: ::engine::ProgramId) -> ::engine::Result<()> {
        Err(::engine::Error::unsupported(self.kind(), "close_program"))
    }

    fn register(
        &mut self,
        _registration: &::engine::ProgramRegistration,
    ) -> ::engine::Result<::engine::ProgramId> {
        Err(::engine::Error::unsupported(
            self.kind(),
            "register_program",
        ))
    }

    fn bind(
        &mut self,
        _binding: &::engine::InstanceBinding,
    ) -> ::engine::Result<::engine::BoundInstance> {
        Err(::engine::Error::unsupported(self.kind(), "bind_instance"))
    }

    fn close(&mut self, _id: ::engine::InstanceId) -> ::engine::Result<u64> {
        Err(::engine::Error::unsupported(self.kind(), "close_instance"))
    }

    fn adapter(
        &mut self,
        _registration: &::engine::adapter::AdapterRegistration,
    ) -> ::engine::Result<()> {
        Err(::engine::Error::unsupported(
            self.kind(),
            "register_adapter",
        ))
    }
}

impl ::engine::Pool for PanickingEngine {
    fn chunk_table(&self) -> ::engine::Result<::engine::chunk::ChunkTable> {
        Err(::engine::Error::unsupported(self.kind(), "chunk_table"))
    }

    fn commit(&mut self, _segments: u32) -> ::engine::Result<()> {
        Err(::engine::Error::unsupported(self.kind(), "commit_segments"))
    }

    fn release(&mut self, _segments: u32) -> ::engine::Result<()> {
        Err(::engine::Error::unsupported(
            self.kind(),
            "release_segments",
        ))
    }

    fn evacuate(&mut self, _evacuation: &::engine::chunk::Evacuation) -> ::engine::Result<()> {
        Err(::engine::Error::unsupported(self.kind(), "evacuate"))
    }
}

impl ::engine::Tiers for PanickingEngine {
    /// A test engine's copies land inside the call: nothing to wait for.
    fn settle(&mut self) -> ::engine::Result<()> {
        Ok(())
    }

    /// A test engine's copies complete inside the call: their sources are
    /// read by the time it returns.
    fn copy_landing(
        &mut self,
        copy: &::engine::chunk::SlotCopy,
        _token: u64,
    ) -> ::engine::Result<bool> {
        ::engine::Tiers::copy(self, copy)?;
        Ok(true)
    }

    fn copy(&mut self, _copy: &::engine::chunk::SlotCopy) -> ::engine::Result<()> {
        Err(::engine::Error::unsupported(self.kind(), "copy_slots"))
    }

    fn read(
        &mut self,
        _slots: &[(::engine::chunk::ShapeId, Vec<u32>)],
    ) -> ::engine::Result<Vec<u8>> {
        Err(::engine::Error::unsupported(self.kind(), "read_tier_slots"))
    }

    fn write(
        &mut self,
        _slots: &[(::engine::chunk::ShapeId, Vec<u32>)],
        _bytes: &[u8],
    ) -> ::engine::Result<()> {
        Err(::engine::Error::unsupported(
            self.kind(),
            "write_tier_slots",
        ))
    }

    fn copy_kv(&mut self, _copy: &::engine::KvCopy) -> ::engine::Result<()> {
        Err(::engine::Error::unsupported(self.kind(), "copy_kv"))
    }
}

/// A control the lane refuses or drops (a panic on the copy, the
/// reply lost) tells what waits on it: else a residency move's copy
/// waits on a completion that never comes, and the move holds its items
/// moving for good (every restore of a pair's other holders waiting on
/// it).
#[test]
fn a_refused_control_tells_its_tracked_completion() {
    let tracked = crate::scheduler::ControlCompletion::new();
    let mut controls = InFlightControls::default();
    controls.settling.push(PendingControl {
        state: ControlSlotState::Posted { id: 41 },
        logical_completion: None,
        process_id: None,
        pipeline_id: None,
        tracked_completion: Some(tracked.clone()),
        operation: "tracked roles copy",
        holds_launches: false,
        prelaunch: false,
        what: String::new(),
        since: crate::rt::Instant::now(),
    });
    let (rollback, _rx) = tokio::sync::mpsc::unbounded_channel();
    BatchScheduler::apply_control_commit(
        41,
        LaneCommit::AsyncControl {
            result: Err("the engine lane dropped this control unanswered".to_string()),
        },
        &mut controls,
        &mut HashMap::new(),
        &mut CohortScheduler::new(1, 1, 1, 1),
        &rollback,
        0,
    );
    assert!(controls.settling.is_empty());
    let told = crate::rt::block_on(async {
        crate::rt::time::timeout(Duration::from_secs(5), tracked.wait()).await
    })
    .expect("told, never left waiting");
    let error = told.expect_err("told it failed");
    assert!(error.to_string().contains("unanswered"), "{error}");
}

/// Fire `fire`'s request: one decode lane in slot `fire`, a page of its own.
fn refused_request(fire: u64) -> Box<PendingRequest> {
    let slot = u32::try_from(fire).expect("a test fire id");
    Box::new(PendingRequest {
        queued: std::time::Instant::now(),
        lora_program: false,
        room_held: None,
        logical_fire_id: fire,
        request: crate::engine::FireRequest::one(crate::engine::fire::lane_of(
            slot,
            vec![100 + slot],
            3,
            vec![slot],
        )),
        instance_id: ::engine::InstanceId(1),
        completion: crate::engine::WorkItemCompletion::new(1, 0),
        process_id: None,
        pipeline_id: Some(ProcessId::from_u128(u128::from(fire))),
        prelaunch_copy: None,
        prelaunch_state_copy: None,
        frame: Some(FrameStamp {
            lane: ProcessId::from_u128(u128::from(fire)),
            seq: 0,
            slot: 0,
            fires: 1,
        }),
    })
}

fn refused_limits() -> SchedulerLimits {
    SchedulerLimits {
        max_forward_requests: 8,
        max_forward_tokens: 64,
        max_page_refs: 64,
        max_context: 0,
        prefill_rows: 0,
        prefill_lanes: 0,
        max_readouts: 0,
        readout_store: 0,
        max_plane_readouts: 0,
        max_replayed_rows: 0,
        max_images: 0,
        max_patch_rows: 0,
        max_clips: 0,
        max_voxel_rows: 0,
        max_mask_bits: 0,
        shapes: None,
    }
}

#[test]
fn worker_every_case() {
    a_panicking_engine_fails_its_launch_instead_of_leaving_it_in_flight();
    a_launch_waits_for_the_copy_queued_ahead_of_it();
    a_held_fire_holds_its_pipeline_s_later_ones();
}

/// A fire held for placement holds what its pipeline queued behind it, and
/// a later held fire of the pipeline, until it goes again: the pipeline's
/// order stands, and another pipeline's fire goes meanwhile.
fn a_held_fire_holds_its_pipeline_s_later_ones() {
    let engine = 9_997;
    let (one, other) = (ProcessId::from_u128(5), ProcessId::from_u128(6));
    let request = |fire: u64, pipeline| {
        let mut request = refused_request(fire);
        request.pipeline_id = Some(pipeline);
        request.prelaunch_copy = None;
        request.prelaunch_state_copy = None;
        request
    };
    let batch = |fire| HeldForPlacement {
        chunks: Vec::new(),
        requests: vec![request(fire, one)],
        solo: false,
        funding: false,
        later: Vec::new(),
        room_after: None,
        held_at: None,
    };
    let mut held = vec![batch(7), batch(8)];
    let mut pending = PendingQueue::default();
    for (fire, pipeline) in [(9, one), (10, other), (11, one)] {
        pending.push_back(QueuedItem::Launch(QueuedLaunch::new(request(
            fire, pipeline,
        ))));
    }
    let fires = |pending: &PendingQueue| -> Vec<u64> {
        pending
            .iter()
            .filter_map(|item| match item {
                QueuedItem::Launch(launch) => Some(launch.request.logical_fire_id),
                _ => None,
            })
            .collect()
    };
    BatchScheduler::hold_behind(&mut held, &mut pending);
    assert_eq!(fires(&pending), [10], "another pipeline's goes meanwhile");
    assert!(BatchScheduler::release_held(
        &mut held,
        &mut pending,
        engine
    ));
    assert!(held.is_empty());
    assert_eq!(fires(&pending), [7, 8, 9, 11, 10]);
    assert_eq!(pending.out_of_order(), None);
}

fn a_launch_waits_for_the_copy_queued_ahead_of_it() {
    let pipeline = ProcessId::from_u128(5);
    let request = PendingRequest {
        queued: std::time::Instant::now(),
        lora_program: false,
        logical_fire_id: 9,
        request: crate::engine::FireRequest::default(),
        instance_id: ::engine::InstanceId(1),
        completion: crate::engine::WorkItemCompletion::new(1, 0),
        process_id: None,
        pipeline_id: Some(pipeline),
        prelaunch_copy: None,
        prelaunch_state_copy: Some(StateCopy::default()),
        frame: None,
        room_held: None,
    };
    let mut pending = PendingQueue::default();
    BatchScheduler::queue_attempt(&mut pending, request);
    let mut cache = ScanCache::default();
    let scan = BatchScheduler::scan_queue(&mut cache, &pending, false);
    assert!(scan.untracked.is_empty(), "behind its copy");
    // The copy is dispatched: the launch rides.
    let copy = pending.pop_front();
    assert!(matches!(copy, Some(QueuedItem::PreLaunchCopy { .. })));
    let mut cache = ScanCache::default();
    let scan = BatchScheduler::scan_queue(&mut cache, &pending, false);
    assert_eq!(scan.untracked, [9]);
}

fn a_panicking_engine_fails_its_launch_instead_of_leaving_it_in_flight() {
    let mut lane = Lane::spawn(
        0,
        Some(crate::engine::backend::wrap_test_engine(PanickingEngine)),
        Arc::new(SchedulerStats::default()),
    );

    let mut answers = Vec::new();
    for token in [7_u64, 8] {
        let answer_rx = lane.fire(
            crate::engine::FrameFire {
                wave_slot: 0,
                steps: vec![crate::engine::StepFire {
                    fire_stamps: Vec::new(),
                    lane_sets: Vec::new(),
                    shapes: None,
                    submission: ::engine::Step {
                        lanes: vec![::engine::Lane::decode(0, 0, 1, 0)],
                        attachments: Vec::new(),
                        media: Vec::new(),
                        voxels: Vec::new(),
                        shape: None,
                    },
                    terminal_cells: Vec::new(),
                    completions: Vec::new(),
                    member_lanes: Vec::new(),
                    instances: vec![::engine::InstanceId(0)],
                }],
            },
            false,
        );
        answers.push((token, answer_rx));
    }

    for (want, answer_rx) in answers {
        let result = crate::rt::block_on(async {
            crate::rt::time::timeout(Duration::from_secs(10), answer_rx).await
        })
        .unwrap_or_else(|_| panic!("token {want} was never answered"))
        .unwrap_or_else(|_| panic!("token {want} was never answered"));
        let Err(err) = result else {
            panic!("a panicking engine cannot have launched anything");
        };
        assert!(
            err.contains("panic"),
            "the failure must say what happened, so an operator restarts \
             rather than retries: {err}"
        );
    }

    let (engine, channels) = lane.shutdown();
    assert!(engine.is_none(), "a poisoned lane hands back no engine");
    assert!(channels.is_empty());
}

/// A handle on no scheduler: what a program's registration by content
/// hash keeps, driven by a registration of the test's own.
fn bare_handle() -> SchedulerHandle {
    let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
    SchedulerHandle {
        inner: Arc::new(SchedulerControl {
            tx,
            active_senders: AtomicUsize::new(0),
            shutdown_wait: Condvar::new(),
            shutdown_gate: Mutex::new(()),
            program_ids: Mutex::new(HashMap::new()),
            program_finished: Default::default(),
            accepting: AtomicBool::new(true),
            stats: Arc::new(SchedulerStats::default()),
            device_domain: ::engine::MemoryDomain::HostPinned,
            codegen_backend: None,
        }),
    }
}

async fn panics_registering() -> Result<::engine::ProgramId> {
    tokio::time::sleep(Duration::from_millis(20)).await;
    panic!("the compile panics")
}

fn registration(hash: u64) -> ProgramRegistration {
    ProgramRegistration {
        program_hash: hash,
        ..ProgramRegistration::default()
    }
}

/// A registration that panics refuses each bind waiting on it by the
/// program's hash, and leaves no entry: the next bind registers afresh.
#[test]
fn a_registration_that_panics_is_refused_by_name_and_forgotten() {
    let handle = bare_handle();
    let refused = crate::rt::block_on(async {
        let binds = (0..3).map(|_| {
            handle.program_id_with(ProcessId::default(), registration(0xbad1), |_, _| {
                panics_registering()
            })
        });
        futures::future::join_all(binds).await
    });
    for bind in refused {
        let why = bind.expect_err("refused").to_string();
        assert!(why.contains("0x000000000000bad1"), "by name: {why}");
    }
    assert!(
        !handle
            .inner
            .program_ids
            .lock()
            .unwrap()
            .contains_key(&0xbad1),
        "no entry is left"
    );
    let retried = crate::rt::block_on(handle.program_id_with(
        ProcessId::default(),
        registration(0xbad1),
        |_, _| async { Ok(::engine::ProgramId(3)) },
    ));
    assert_eq!(retried.expect("registers afresh"), ::engine::ProgramId(3));
}

/// Case B, tree 3: a batch held for room carried fires of several
/// processes; one of them was parked, and the whole batch waited for its
/// restore, which waited on the room the others' fires held. The fires of
/// a parked process stay held with their marks and what their pipelines
/// queued behind them; the others go now, their marks off. A held fire of
/// a process that failed goes no more: it is rejected, and its mark goes.
#[tokio::test(flavor = "current_thread")]
async fn a_held_batch_lets_the_resident_ones_fires_go_without_the_parked_ones() {
    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let engine = 9_995;
    let model = crate::store::registry::register_model(16, &[64], &[2]);
    let planner = Arc::new(crate::planner::ResidencyPlanner::new(Arc::new(
        crate::planner::RegistryPool::new(model, 0, true),
    )));
    crate::planner::set_test_planner(0, engine, Some(planner.clone()));
    let (resident, parked) = (ProcessId::from_u128(41), ProcessId::from_u128(42));
    for pid in [resident, parked] {
        planner.register(pid);
        planner.note_admitted(pid);
    }
    let request = |fire: u64, pid: ProcessId| {
        let mut request = refused_request(fire);
        request.pipeline_id = Some(pid);
        request.process_id = Some(pid);
        request.room_held = Some(planner.fire_held_for_room(pid));
        request.frame = None;
        request
    };
    let launch = |fire: u64, pid: ProcessId| {
        let mut request = refused_request(fire);
        request.pipeline_id = Some(pid);
        request.process_id = Some(pid);
        request.frame = None;
        QueuedItem::Launch(QueuedLaunch::new(request))
    };
    let mut held = vec![HeldForPlacement {
        chunks: Vec::new(),
        requests: vec![request(7, resident), request(8, parked)],
        solo: false,
        funding: false,
        later: vec![launch(9, parked), launch(10, resident)],
        room_after: None,
        held_at: None,
    }];
    planner.park_for_test(parked);
    let mut pending = PendingQueue::default();
    let fires = |pending: &PendingQueue| -> Vec<u64> {
        pending
            .iter()
            .filter_map(|item| match item {
                QueuedItem::Launch(launch) => Some(launch.request.logical_fire_id),
                _ => None,
            })
            .collect()
    };
    assert!(BatchScheduler::release_held(
        &mut held,
        &mut pending,
        engine
    ));
    assert_eq!(fires(&pending), [7, 10], "the resident one's go, in order");
    assert!(!planner.room_held(resident), "its mark went with its fire");
    assert_eq!(held.len(), 1);
    assert_eq!(
        held[0]
            .requests
            .iter()
            .map(|request| request.logical_fire_id)
            .collect::<Vec<_>>(),
        [8],
        "the parked one's fire stays held"
    );
    assert_eq!(
        held[0].later.len(),
        1,
        "with what its pipeline queued behind it"
    );
    assert!(planner.room_held(parked), "its mark on");

    // It fails while parked: its held fire goes no more.
    planner.fail_for_test(parked);
    let completion = held[0].requests[0].completion.clone();
    let mut pending = PendingQueue::default();
    BatchScheduler::release_held(&mut held, &mut pending, engine);
    assert!(completion.is_settled(), "its held fire is rejected");
    assert!(!planner.room_held(parked), "and its mark gone");
    assert!(held.is_empty());
    crate::planner::set_test_planner(0, engine, None);
}
