use super::*;
use ::engine::Engine;

mod give_back;
mod refused_lane;

/// Refuses or panics at all it is asked but the close of the channel `closes`
/// names, which it notes there.
#[derive(Default)]
pub(in crate::scheduler) struct PanickingEngine {
    pub(in crate::scheduler) closes: Option<(::engine::ChannelId, Arc<AtomicBool>)>,
}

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

    fn channels(&mut self) -> Option<&mut dyn ::engine::Channels> {
        Some(self)
    }

    fn channels_ref(&self) -> Option<&dyn ::engine::Channels> {
        Some(self)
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

    fn close(&mut self, _id: ::engine::InstanceId) -> ::engine::Result<()> {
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

impl ::engine::Channels for PanickingEngine {
    fn open(
        &mut self,
        _: &::engine::ChannelRegistration,
    ) -> ::engine::Result<::engine::RegisteredChannel> {
        Err(::engine::Error::unsupported(
            self.kind(),
            "register_channel",
        ))
    }

    fn close(&mut self, id: ::engine::ChannelId) -> ::engine::Result<()> {
        match &self.closes {
            Some((of, closed)) if *of == id => {
                closed.store(true, Ordering::Relaxed);
                Ok(())
            }
            _ => Err(::engine::Error::Closed {
                what: "channel",
                id: id.0,
            }),
        }
    }

    fn publish(&mut self, _: ::engine::InstanceId, _: u32, _: &[u8]) -> ::engine::Result<bool> {
        Ok(false)
    }

    fn take(&mut self, _: ::engine::InstanceId, _: u32) -> ::engine::Result<Option<Vec<u8>>> {
        Ok(None)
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
        completion: tracked.clone(),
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
        behind_held: None,
        placement_refused: false,
        held_since: None,
        give_back: None,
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
        beside_rows: 0,
        prefill_lanes: 0,
        max_readouts: 0,
        readout_store: 0,
        max_plane_readouts: 0,
        max_replayed_rows: 0,
        max_images: 0,
        max_patch_rows: 0,
        max_clips: 0,
        max_mask_bits: 0,
        shapes: None,
    }
}

#[test]
fn worker_every_case() {
    a_panicking_engine_fails_its_launch_instead_of_leaving_it_in_flight();
    a_held_fire_holds_its_pipeline_s_later_ones();
    a_single_passed_over_holds_its_pipeline_s_later_launches();
    a_fire_sent_back_behind_waits_and_another_pipeline_s_go_again_at_once();
    a_fire_of_a_set_waits_behind_a_lower_held_fire_of_it_from_another_pipeline();
    a_launch_passed_over_holds_another_pipeline_s_later_one_on_its_set();
    a_launch_passed_over_for_its_set_holds_its_pipeline_s_later_ones();
    a_launch_behind_a_held_fire_holds_another_pipeline_s_later_one_on_its_set();
    a_launch_released_behind_another_s_fire_waits_for_a_lower_one_of_its_set();
    batches_holding_each_other_s_later_fires_wait_only_on_lower_ones();
    batches_released_together_go_in_their_fires_order_over_pipelines();
    a_launch_asked_after_a_lower_one_of_its_set_went_back_goes_back_too();
}

/// The fires of `pending`, in the order they stand.
fn fires_in_order(pending: &PendingQueue) -> Vec<u64> {
    pending
        .iter()
        .filter_map(|item| match item {
            QueuedItem::Launch(launch) => Some(launch.request.logical_fire_id),
            _ => None,
        })
        .collect()
}

/// A batch holding 811 of one pipeline on set T with 812 of it on S
/// behind, and one after it holding 810 of another on S, both with room:
/// nothing waits, and 810 goes ahead of 812, whose set it fires on first,
/// as the fires were made.
fn batches_released_together_go_in_their_fires_order_over_pipelines() {
    let engine = 9_993;
    let mut map = crate::store::genmap::GenMap::<crate::store::kv::page_table::WsMarker, ()>::new();
    let (s, t) = (map.insert(()), map.insert(()));
    let (p, q) = (ProcessId::from_u128(85), ProcessId::from_u128(86));
    let mut held = vec![
        held_batch(
            [on_set(held_fire(811, q), t)],
            vec![QueuedItem::Launch(QueuedLaunch::new(on_set(
                held_fire(812, q),
                s,
            )))],
            false,
        ),
        held_batch([on_set(held_fire(810, p), s)], Vec::new(), false),
    ];
    let mut pending = PendingQueue::default();
    assert!(BatchScheduler::release_held(
        &mut held,
        &mut pending,
        engine,
        None
    ));
    assert_eq!(fires_in_order(&pending), [810, 811, 812]);
    assert!(held.is_empty());
}

/// 810 of one pipeline on S is held for room. Released: 814 of a second
/// pipeline on T (its batch held first), and a batch of 811 of a third on
/// U with 812 of it on S and T behind. 811 goes; 812 goes back behind
/// 810, and 814, made after 812 and firing on T, goes back behind 812,
/// not out ahead of it. Once 810 has room, all go in order.
fn a_launch_asked_after_a_lower_one_of_its_set_went_back_goes_back_too() {
    let engine = 9_993;
    let mut map = crate::store::genmap::GenMap::<crate::store::kv::page_table::WsMarker, ()>::new();
    let (s, t, u) = (map.insert(()), map.insert(()), map.insert(()));
    let (p, q, r) = (
        ProcessId::from_u128(87),
        ProcessId::from_u128(88),
        ProcessId::from_u128(89),
    );
    let mut both = held_fire(812, q);
    let lane = both.request.lanes[0].clone();
    both.request.lanes.push(lane);
    both.request.lanes[0].ws = Some(s);
    both.request.lanes[1].ws = Some(t);
    let mut held = vec![
        held_batch([on_set(held_fire(810, p), s)], Vec::new(), true),
        held_batch([on_set(held_fire(814, r), t)], Vec::new(), false),
        held_batch(
            [on_set(held_fire(811, q), u)],
            vec![QueuedItem::Launch(QueuedLaunch::new(both))],
            false,
        ),
    ];
    let mut pending = PendingQueue::default();
    assert!(BatchScheduler::release_held(
        &mut held,
        &mut pending,
        engine,
        None
    ));
    assert_eq!(
        fires_in_order(&pending),
        [811],
        "814 does not go ahead of 812 on T"
    );
    assert_eq!(held.len(), 1);
    assert_eq!(later_fires(&held[0]), [812, 814]);
    held[0].room_after = None;
    let mut pending = PendingQueue::default();
    assert!(BatchScheduler::release_held(
        &mut held,
        &mut pending,
        engine,
        None
    ));
    assert_eq!(fires_in_order(&pending), [810, 812, 814]);
    assert!(held.is_empty());
}

/// 810 of one pipeline on set S is held for room. Another batch holds 811
/// of a second pipeline on set T, and 812 of that pipeline on S waits
/// behind 811 (in its `later`). That batch goes: 811 goes with it, and 812
/// goes back behind 810, whose set it fires on, not out ahead of it. Once
/// 810 goes, 812 goes after it.
fn a_launch_released_behind_another_s_fire_waits_for_a_lower_one_of_its_set() {
    let engine = 9_993;
    let mut map = crate::store::genmap::GenMap::<crate::store::kv::page_table::WsMarker, ()>::new();
    let (s, t) = (map.insert(()), map.insert(()));
    let (p, q) = (ProcessId::from_u128(81), ProcessId::from_u128(82));
    let mut held = vec![
        held_batch([on_set(held_fire(810, p), s)], Vec::new(), true),
        held_batch(
            [on_set(held_fire(811, q), t)],
            vec![QueuedItem::Launch(QueuedLaunch::new(on_set(
                held_fire(812, q),
                s,
            )))],
            false,
        ),
    ];
    let mut pending = PendingQueue::default();
    assert!(BatchScheduler::release_held(
        &mut held,
        &mut pending,
        engine,
        None
    ));
    assert_eq!(
        fires_by_pipeline(&pending),
        HashMap::from([(q, vec![811])]),
        "812 does not go ahead of 810 on S"
    );
    assert_eq!(held.len(), 1);
    assert_eq!(later_fires(&held[0]), [812], "it waits behind 810");
    held[0].room_after = None;
    let mut pending = PendingQueue::default();
    assert!(BatchScheduler::release_held(
        &mut held,
        &mut pending,
        engine,
        None
    ));
    let order: Vec<u64> = pending
        .iter()
        .filter_map(|item| match item {
            QueuedItem::Launch(launch) => Some(launch.request.logical_fire_id),
            _ => None,
        })
        .collect();
    assert_eq!(order, [810, 812]);
    assert!(held.is_empty());
}

/// 5088 of one pipeline is held for room with 5093 of another queued
/// behind it; another batch holds 5090 of that other pipeline. Only a
/// waiting fire with a lower id holds a fire back: 5090 goes, though a
/// later fire of its pipeline waits, and 5093 then goes behind it once
/// 5088 has room. Neither batch waits on the other.
fn batches_holding_each_other_s_later_fires_wait_only_on_lower_ones() {
    let engine = 9_993;
    let (q, p) = (ProcessId::from_u128(83), ProcessId::from_u128(84));
    let mut held = vec![
        held_batch([held_fire(5088, q)], vec![queued_fire(5093, p)], true),
        held_batch([held_fire(5090, p)], Vec::new(), false),
    ];
    let mut pending = PendingQueue::default();
    assert!(BatchScheduler::release_held(
        &mut held,
        &mut pending,
        engine,
        None
    ));
    assert_eq!(
        fires_by_pipeline(&pending),
        HashMap::from([(p, vec![5090])])
    );
    assert_eq!(held.len(), 1);
    held[0].room_after = None;
    let mut pending = PendingQueue::default();
    assert!(BatchScheduler::release_held(
        &mut held,
        &mut pending,
        engine,
        None
    ));
    assert_eq!(
        fires_by_pipeline(&pending),
        HashMap::from([(q, vec![5088]), (p, vec![5093])])
    );
    assert!(held.is_empty());
}

/// Fire 800 of p is held for room; the lane sent back a frame of 801 of p
/// (behind 800) and 900 of q. 900 goes again at once, alone, without
/// waiting for room or for 800; 801 waits behind 800, and does not go out
/// with 900 again. Once 800 goes, 801 goes after it.
fn a_fire_sent_back_behind_waits_and_another_pipeline_s_go_again_at_once() {
    let engine = 9_990;
    let (p, q) = (ProcessId::from_u128(61), ProcessId::from_u128(62));
    let mut held = vec![held_batch([held_fire(800, p)], Vec::new(), true)];
    BatchScheduler::hold_sent_back(
        &mut held,
        vec![held_fire(801, p), held_fire(900, q)],
        &[801],
        engine,
    );
    let mut pending = PendingQueue::default();
    pending.push_back(queued_fire(901, q));
    BatchScheduler::hold_behind(&mut held, &mut pending, 0);
    assert!(BatchScheduler::release_held(
        &mut held,
        &mut pending,
        engine,
        None
    ));
    let fires = fires_by_pipeline(&pending);
    assert_eq!(fires[&q], [900, 901], "q's go again at once, in order");
    assert!(!fires.contains_key(&p), "801 waits behind 800");
    assert_eq!(held.len(), 2, "800, and 801 behind it");
    // Room comes for 800: it goes, and 801 after it.
    held[0].room_after = None;
    let mut pending = PendingQueue::default();
    assert!(BatchScheduler::release_held(
        &mut held,
        &mut pending,
        engine,
        None
    ));
    assert_eq!(fires_by_pipeline(&pending)[&p], [800, 801]);
    assert!(held.is_empty());
}

/// A test fire with every lane on `set`.
fn on_set(
    mut request: Box<PendingRequest>,
    set: crate::store::kv::page_table::WorkingSetId,
) -> Box<PendingRequest> {
    for lane in &mut request.request.lanes {
        lane.ws = Some(set);
    }
    request
}

/// A set fired on by the next pipeline of a process (the one before closed
/// with a fire held for room): a fire of the next with a higher id waits
/// behind the held one, held and queued alike, and its pipeline's later
/// ones behind it; one with a lower id goes. When room comes, all go in
/// order.
fn a_fire_of_a_set_waits_behind_a_lower_held_fire_of_it_from_another_pipeline() {
    let engine = 9_992;
    let mut map = crate::store::genmap::GenMap::<crate::store::kv::page_table::WsMarker, ()>::new();
    let set = map.insert(());
    let (p, next) = (ProcessId::from_u128(71), ProcessId::from_u128(72));
    let on = |fire: u64, pipeline: ProcessId| on_set(held_fire(fire, pipeline), set);
    // Queued: the lower one goes, the higher waits, its pipeline's next
    // (of no set) behind it.
    let mut held = vec![held_batch([on(810, p)], Vec::new(), true)];
    let mut pending = PendingQueue::default();
    pending.push_back(QueuedItem::Launch(QueuedLaunch::new(on(805, next))));
    pending.push_back(QueuedItem::Launch(QueuedLaunch::new(on(812, next))));
    pending.push_back(queued_fire(813, next));
    BatchScheduler::hold_behind(&mut held, &mut pending, 0);
    assert_eq!(
        fires_by_pipeline(&pending)[&next],
        [805],
        "the lower id goes"
    );
    assert_eq!(later_fires(&held[0]), [812, 813]);
    held[0].room_after = None;
    let mut pending = PendingQueue::default();
    assert!(BatchScheduler::release_held(
        &mut held,
        &mut pending,
        engine,
        None
    ));
    let fires = fires_by_pipeline(&pending);
    assert_eq!(
        (&fires[&p][..], &fires[&next][..]),
        (&[810][..], &[812, 813][..])
    );
    // Sent back behind it: the fire behind does not come round while the
    // lower one of its set waits; a lower one sent back with it goes.
    let mut held = vec![held_batch([on(820, p)], Vec::new(), true)];
    BatchScheduler::hold_sent_back(&mut held, vec![on(815, next), on(821, next)], &[821], 0);
    let mut pending = PendingQueue::default();
    assert!(BatchScheduler::release_held(
        &mut held,
        &mut pending,
        engine,
        None
    ));
    assert_eq!(fires_by_pipeline(&pending)[&next], [815]);
    assert_eq!(held.len(), 2, "820, and 821 behind it");
    let mut pending = PendingQueue::default();
    assert!(!BatchScheduler::release_held(
        &mut held,
        &mut pending,
        engine,
        None
    ));
    assert!(
        pending.is_empty(),
        "821 does not come round while 820 waits"
    );
    held[0].room_after = None;
    assert!(BatchScheduler::release_held(
        &mut held,
        &mut pending,
        engine,
        None
    ));
    let fires = fires_by_pipeline(&pending);
    assert_eq!(
        (&fires[&p][..], &fires[&next][..]),
        (&[820][..], &[821][..])
    );
    assert!(held.is_empty());
}

/// A single (fired alone) passed over because riders came before it
/// holds its pipeline's later launches behind it: they do not ride ahead
/// of it. With a plain launch of another pipeline, the single N and its
/// pipeline's plain N + 1 queued, the other goes alone, then N, then N + 1.
fn a_single_passed_over_holds_its_pipeline_s_later_launches() {
    let (x, p) = (ProcessId::from_u128(41), ProcessId::from_u128(42));
    let mut single = QueuedLaunch::new(held_fire(657, p));
    single.solo = true;
    let mut pending = PendingQueue::default();
    pending.push_back(queued_fire(656, x));
    pending.push_back(QueuedItem::Launch(single));
    pending.push_back(queued_fire(659, p));
    let mut went = Vec::new();
    while !pending.is_empty() {
        let mut cache = ScanCache::default();
        let scan = BatchScheduler::scan_queue(&mut cache, &pending, false);
        assert!(!scan.untracked.is_empty(), "something goes");
        let batch = scan.untracked.clone();
        let mut kept = VecDeque::new();
        for item in std::mem::take(&mut pending.items) {
            match &item {
                QueuedItem::Launch(launch) if batch.contains(&launch.fire_id) => {}
                _ => kept.push_back(item),
            }
        }
        pending.replace(kept);
        went.push(batch);
    }
    assert_eq!(went, [vec![656], vec![657], vec![659]]);
}

/// Takes batches out of `pending` as dispatch would, one scan each, until
/// it is empty: the fires of each, in order.
fn batches_of(pending: &mut PendingQueue) -> Vec<Vec<u64>> {
    let mut went = Vec::new();
    while !pending.is_empty() {
        let mut cache = ScanCache::default();
        let scan = BatchScheduler::scan_queue(&mut cache, pending, false);
        assert!(!scan.untracked.is_empty(), "something goes");
        let batch = scan.untracked.clone();
        let mut kept = VecDeque::new();
        for item in std::mem::take(&mut pending.items) {
            match &item {
                QueuedItem::Launch(launch) if batch.contains(&launch.fire_id) => {}
                _ => kept.push_back(item),
            }
        }
        pending.replace(kept);
        went.push(batch);
    }
    went
}

/// A single of one pipeline passed over (riders came before it) holds a
/// later launch of another pipeline on its kv set: that one does not ride
/// ahead of it. With a rider, the single 810 of P and P''s plain 812 on its
/// set queued, the rider goes alone, then 810, then 812.
fn a_launch_passed_over_holds_another_pipeline_s_later_one_on_its_set() {
    let mut map = crate::store::genmap::GenMap::<crate::store::kv::page_table::WsMarker, ()>::new();
    let set = map.insert(());
    let (x, p, next) = (
        ProcessId::from_u128(81),
        ProcessId::from_u128(82),
        ProcessId::from_u128(83),
    );
    let mut single = QueuedLaunch::new(on_set(held_fire(810, p), set));
    single.solo = true;
    let mut pending = PendingQueue::default();
    pending.push_back(queued_fire(805, x));
    pending.push_back(QueuedItem::Launch(single));
    pending.push_back(QueuedItem::Launch(QueuedLaunch::new(on_set(
        held_fire(812, next),
        set,
    ))));
    assert_eq!(batches_of(&mut pending), [vec![805], vec![810], vec![812]]);
}

/// A launch passed over for a set holds its pipeline's later ones, of no
/// set, behind it: [X, single 810 of P on S, 812 of P' on S, 813 of P' of
/// no set] go X, then 810, then 812, then 813.
fn a_launch_passed_over_for_its_set_holds_its_pipeline_s_later_ones() {
    let mut map = crate::store::genmap::GenMap::<crate::store::kv::page_table::WsMarker, ()>::new();
    let set = map.insert(());
    let (x, p, next) = (
        ProcessId::from_u128(84),
        ProcessId::from_u128(85),
        ProcessId::from_u128(86),
    );
    let mut single = QueuedLaunch::new(on_set(held_fire(810, p), set));
    single.solo = true;
    let mut pending = PendingQueue::default();
    pending.push_back(queued_fire(805, x));
    pending.push_back(QueuedItem::Launch(single));
    pending.push_back(QueuedItem::Launch(QueuedLaunch::new(on_set(
        held_fire(812, next),
        set,
    ))));
    pending.push_back(queued_fire(813, next));
    assert_eq!(
        batches_of(&mut pending),
        [vec![805], vec![810], vec![812], vec![813]]
    );
}

/// A launch waiting behind a held fire, on two kv sets, holds another
/// pipeline's later launch on either of them.
fn a_launch_behind_a_held_fire_holds_another_pipeline_s_later_one_on_its_set() {
    let mut map = crate::store::genmap::GenMap::<crate::store::kv::page_table::WsMarker, ()>::new();
    let (s, t) = (map.insert(()), map.insert(()));
    let (p, q, r) = (
        ProcessId::from_u128(91),
        ProcessId::from_u128(92),
        ProcessId::from_u128(93),
    );
    let mut two = held_fire(812, q);
    let lane = two.request.lanes[0].clone();
    two.request.lanes.push(lane);
    two.request.lanes[0].ws = Some(s);
    two.request.lanes[1].ws = Some(t);
    let mut held = vec![held_batch(
        [on_set(held_fire(810, p), s)],
        vec![QueuedItem::Launch(QueuedLaunch::new(two))],
        true,
    )];
    let mut pending = PendingQueue::default();
    pending.push_back(QueuedItem::Launch(QueuedLaunch::new(on_set(
        held_fire(814, r),
        t,
    ))));
    BatchScheduler::hold_behind(&mut held, &mut pending, 0);
    assert!(pending.is_empty(), "814 on t waits behind 812");
    assert_eq!(later_fires(&held[0]), [812, 814]);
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
        request
    };
    let batch = |fire| HeldForPlacement {
        requests: vec![request(fire, one)],
        solo: false,
        later: Vec::new(),
        room_after: None,
        held_at: None,
        for_room: false,
        away: false,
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
    BatchScheduler::hold_behind(&mut held, &mut pending, 0);
    assert_eq!(fires(&pending), [10], "another pipeline's goes meanwhile");
    assert!(BatchScheduler::release_held(
        &mut held,
        &mut pending,
        engine,
        None
    ));
    assert!(held.is_empty());
    assert_eq!(fires(&pending), [7, 8, 9, 11, 10]);
    assert_eq!(pending.out_of_order(), None);
}

fn a_panicking_engine_fails_its_launch_instead_of_leaving_it_in_flight() {
    let mut lane = Lane::spawn(
        0,
        Some(crate::engine::backend::wrap_test_engine(
            PanickingEngine::default(),
        )),
        Arc::new(SchedulerStats::default()),
    );

    let mut answers = Vec::new();
    for token in [7_u64, 8] {
        let answer_rx = lane.fire(
            crate::engine::FrameFire {
                cleared: 1,
                wave_slot: 0,
                steps: vec![crate::engine::StepFire {
                    fire_stamps: Vec::new(),
                    pipelines: Vec::new(),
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

/// Fire `fire` of `pipeline`, held or queued behind a held one.
fn held_fire(fire: u64, pipeline: ProcessId) -> Box<PendingRequest> {
    let mut request = refused_request(fire);
    request.pipeline_id = Some(pipeline);
    request.frame = None;
    request
}

fn held_batch(
    requests: impl IntoIterator<Item = Box<PendingRequest>>,
    later: Vec<QueuedItem>,
    waits: bool,
) -> HeldForPlacement {
    HeldForPlacement {
        requests: requests.into_iter().collect(),
        solo: false,
        later,
        // Short of room, it waits: no landing comes past this count.
        room_after: waits.then_some(u64::MAX),
        held_at: None,
        for_room: false,
        away: false,
    }
}

fn queued_fire(fire: u64, pipeline: ProcessId) -> QueuedItem {
    QueuedItem::Launch(QueuedLaunch::new(held_fire(fire, pipeline)))
}

/// The fires of `pending`, by pipeline, in the order they stand.
fn fires_by_pipeline(pending: &PendingQueue) -> HashMap<ProcessId, Vec<u64>> {
    let mut fires: HashMap<ProcessId, Vec<u64>> = HashMap::new();
    for item in pending.iter() {
        if let QueuedItem::Launch(launch) = item {
            fires
                .entry(launch.pipeline_id.expect("a pipeline"))
                .or_default()
                .push(launch.request.logical_fire_id);
        }
    }
    fires
}

fn later_fires(batch: &HeldForPlacement) -> Vec<u64> {
    batch
        .later
        .iter()
        .filter_map(|item| match item {
            QueuedItem::Launch(launch) => Some(launch.request.logical_fire_id),
            _ => None,
        })
        .collect()
}

/// Case B at 11,500 MiB: fire 5088 of a pipeline was held for room and
/// 5093 and 5094, queued behind it, were held with it; a batch held after
/// it carried 5090 of that pipeline, refused behind 5088, beside another
/// pipeline's 5089. Released by batch, 5093 went ahead of 5090 and the
/// lane sent it back behind 5090 again and again. Each pipeline's
/// launches go in its order across the batches; while 5090 is still
/// held, 5093 and 5094 go back behind it.
#[test]
fn held_launches_go_in_their_pipelines_order_across_batches() {
    let engine = 9_993;
    let (p, q) = (ProcessId::from_u128(51), ProcessId::from_u128(52));
    let batches = |second_waits: bool| {
        vec![
            held_batch(
                vec![held_fire(5088, p)],
                vec![queued_fire(5093, p), queued_fire(5094, p)],
                false,
            ),
            held_batch(
                vec![held_fire(5089, q), held_fire(5090, p)],
                Vec::new(),
                second_waits,
            ),
        ]
    };
    let mut held = batches(false);
    let mut pending = PendingQueue::default();
    assert!(BatchScheduler::release_held(
        &mut held,
        &mut pending,
        engine,
        None
    ));
    let fires = fires_by_pipeline(&pending);
    assert_eq!(fires[&p], [5088, 5090, 5093, 5094], "in its order");
    assert_eq!(fires[&q], [5089]);
    assert!(held.is_empty());

    // The second batch still short of room: 5088 goes, and what its
    // pipeline queued past 5090 goes back behind 5090.
    let mut held = batches(true);
    let mut pending = PendingQueue::default();
    assert!(BatchScheduler::release_held(
        &mut held,
        &mut pending,
        engine,
        None
    ));
    assert_eq!(fires_by_pipeline(&pending)[&p], [5088]);
    assert_eq!(held.len(), 1);
    assert_eq!(later_fires(&held[0]), [5093, 5094], "behind 5090");
}

/// Two batches, each holding an earlier fire of the other's pipeline: a
/// release by batch would misorder one of them, whichever went first.
/// Released together, each pipeline's fires go in its order; with the
/// second still held, the first's fire of a pipeline the second holds
/// earlier goes back behind it, and its other fire goes.
#[test]
fn crossed_held_batches_release_each_pipeline_in_its_order() {
    let engine = 9_992;
    let (p, q) = (ProcessId::from_u128(53), ProcessId::from_u128(54));
    let batches = |second_waits: bool| {
        vec![
            held_batch(vec![held_fire(1, p), held_fire(4, q)], Vec::new(), false),
            held_batch(
                vec![held_fire(2, q), held_fire(3, p)],
                Vec::new(),
                second_waits,
            ),
        ]
    };
    let mut held = batches(false);
    let mut pending = PendingQueue::default();
    assert!(BatchScheduler::release_held(
        &mut held,
        &mut pending,
        engine,
        None
    ));
    let fires = fires_by_pipeline(&pending);
    assert_eq!(fires[&p], [1, 3]);
    assert_eq!(fires[&q], [2, 4]);

    let mut held = batches(true);
    let mut pending = PendingQueue::default();
    assert!(BatchScheduler::release_held(
        &mut held,
        &mut pending,
        engine,
        None
    ));
    let fires = fires_by_pipeline(&pending);
    assert_eq!(fires[&p], [1], "p's first goes");
    assert!(!fires.contains_key(&q), "q's 4 waits behind its 2");
    assert_eq!(later_fires(&held[0]), [4]);
}

/// Fire `fire` of `pipeline`, of process `process`, held.
fn held_fire_of(fire: u64, pipeline: ProcessId, process: ProcessId) -> Box<PendingRequest> {
    let mut request = held_fire(fire, pipeline);
    request.process_id = Some(process);
    request
}

/// A held fire of an ended process, by its process or its pipeline, leaves
/// its batch failed unfired, with what its pipeline queued behind it: its
/// process's teardown waits for it before it gives its leases back. The
/// others held beside it keep their order and go again at once.
#[test]
fn a_held_fire_of_an_ended_process_leaves_its_batch() {
    let engine = 9_991;
    let pid = |n: u128| ProcessId::from_u128(n);
    // Ten pipelines, one process each; 0x05 and 0x0e are refused.
    let pipelines: Vec<ProcessId> = (0x05..=0x0f).filter(|n| *n != 0x07).map(pid).collect();
    let process = |pipeline: ProcessId| pid(0x100 + pipeline.as_u128());
    let (dead, dead_late) = (pid(0x05), pid(0x0e));
    let fire = |at: usize| 60 + at as u64;
    let mut held = vec![
        held_batch(
            pipelines[..5]
                .iter()
                .enumerate()
                .map(|(at, p)| held_fire_of(fire(at), *p, process(*p))),
            vec![QueuedItem::Launch(QueuedLaunch::new(held_fire_of(
                113,
                dead,
                process(dead),
            )))],
            true,
        ),
        held_batch(
            pipelines[5..]
                .iter()
                .enumerate()
                .map(|(at, p)| held_fire_of(fire(5 + at), *p, process(*p))),
            Vec::new(),
            true,
        ),
        held_batch(
            vec![held_fire_of(200, dead_late, process(dead_late))],
            Vec::new(),
            true,
        ),
    ];
    let completions: Vec<_> = held
        .iter()
        .flat_map(|batch| {
            batch
                .requests
                .iter()
                .map(|request| (request.pipeline_id, request.completion.clone()))
                .chain(batch.later.iter().filter_map(|item| match item {
                    QueuedItem::Launch(launch) => {
                        Some((launch.pipeline_id, launch.completion.clone()))
                    }
                    _ => None,
                }))
                .collect::<Vec<_>>()
        })
        .collect();
    let mut pending = PendingQueue::default();
    // Short of room, nothing goes, and nothing ended: all stay held.
    assert!(!BatchScheduler::reject_ended_held(
        &mut held,
        &HashSet::new()
    ));
    assert!(!BatchScheduler::release_held(
        &mut held,
        &mut pending,
        engine,
        None
    ));
    assert_eq!(held.len(), 3);

    // Refused by name: the process is terminated (by its process id) ...
    let mut ended = HashSet::from([process(dead)]);
    // ... and a client gone, said for its lane (by its pipeline id).
    ended.insert(dead_late);
    assert!(BatchScheduler::reject_ended_held(&mut held, &ended));
    assert_eq!(held.len(), 2, "the batch of only an ended fire goes");
    for (pipeline, completion) in &completions {
        let gone = *pipeline == Some(dead) || *pipeline == Some(dead_late);
        assert_eq!(completion.is_settled(), gone, "{pipeline:?}");
    }
    assert!(
        held.iter().all(|batch| batch.later.is_empty()),
        "what the ended pipeline queued behind its fire leaves with it"
    );
    // The others go again at once: the room may be there now.
    assert!(BatchScheduler::release_held(
        &mut held,
        &mut pending,
        engine,
        None
    ));
    assert!(held.is_empty());
    let fires = fires_by_pipeline(&pending);
    assert!(!fires.contains_key(&dead) && !fires.contains_key(&dead_late));
    assert_eq!(fires.len(), 8, "the eight alive pipelines");
    assert!(fires.values().all(|fires| fires.len() == 1));
}

/// A client gone while its fire is held, and a fire in flight when its
/// process ended and refused for room after: the Terminate the process's
/// end posts names it, and the next pass takes its held fire out, so the
/// other process's fire goes alone.
#[test]
fn a_fire_held_after_its_process_left_leaves_too() {
    let engine = 9_990;
    let (gone, stays) = (ProcessId::from_u128(0x71), ProcessId::from_u128(0x72));
    let mut terminated = HashSet::new();
    let leave = |terminated: &mut HashSet<ProcessId>, pid| {
        BatchScheduler::enqueue_item(
            &mut PendingQueue::default(),
            &mut Vec::new(),
            terminated,
            &HashMap::new(),
            refused_limits(),
            16,
            &mut false,
            &mut CohortScheduler::new(1, 1, 1, 1),
            SchedulerItem::PipelineLeave(pid, None, LeaveKind::Terminate, None),
        );
    };
    let ours = held_fire_of(1, ProcessId::from_u128(0x81), gone);
    let theirs = held_fire_of(2, ProcessId::from_u128(0x82), stays);
    let (ours_done, theirs_done) = (ours.completion.clone(), theirs.completion.clone());
    // The client disconnects: its process ends while nothing of it is held.
    leave(&mut terminated, gone);
    // Its fire, in flight then, comes back refused for room beside another.
    let mut held = vec![held_batch(vec![ours, theirs], Vec::new(), true)];
    let mut pending = PendingQueue::default();
    assert!(BatchScheduler::reject_ended_held(&mut held, &terminated));
    assert!(
        ours_done.is_settled(),
        "failed unfired, its teardown goes on"
    );
    assert!(!theirs_done.is_settled());
    assert!(BatchScheduler::release_held(
        &mut held,
        &mut pending,
        engine,
        None
    ));
    assert_eq!(
        fires_by_pipeline(&pending)
            .into_values()
            .collect::<Vec<_>>(),
        [vec![2]],
        "the other goes at once, alone"
    );
}

/// Ten lanes of ten pipelines, two prefill chunks of 1,024 rows and eight
/// decode rows, 2,056 rows together, past the 2,048 rung standing, and
/// the pool has no room to raise it. Each fits any rung from 1,024 alone.
/// Refused only the rung, they go again at once, with no landing or room
/// come, one by one, each pipeline's later fire behind its own. Refused
/// anything else, or one fire alone, it waits for room.
#[test]
fn fires_refused_only_a_wider_rung_go_again_at_once_one_by_one() {
    let refusal = |resource| {
        format!(
            "vm memory flush: {}",
            ::engine::error::Error::Exhausted {
                resource,
                wanted: 7,
                available: 1,
            }
        )
    };
    let rung = refusal(::engine::error::FIRE_RUNG);
    assert!(super::retire::refused_only_the_rung(10, &rung));
    assert!(
        !super::retire::refused_only_the_rung(1, &rung),
        "one fire past the rung alone waits for room"
    );
    assert!(!super::retire::refused_only_the_rung(
        10,
        &refusal("chunks")
    ));
    assert!(!super::retire::refused_only_the_rung(
        10,
        &refusal("kv_pages")
    ));

    let engine = 9_991;
    let pipelines: Vec<ProcessId> = (0..10).map(|n| ProcessId::from_u128(70 + n)).collect();
    let mut batch = held_batch(
        pipelines
            .iter()
            .zip(700..)
            .map(|(&pipeline, fire)| held_fire(fire, pipeline)),
        vec![queued_fire(720, pipelines[0])],
        false,
    );
    batch.solo = true;
    let mut held = vec![batch];
    let mut pending = PendingQueue::default();
    assert!(BatchScheduler::release_held(
        &mut held,
        &mut pending,
        engine,
        None
    ));
    assert!(held.is_empty(), "nothing waits for room");
    let launches: Vec<(u64, bool)> = pending
        .iter()
        .filter_map(|item| match item {
            QueuedItem::Launch(launch) => Some((launch.request.logical_fire_id, launch.solo)),
            _ => None,
        })
        .collect();
    let mut want: Vec<(u64, bool)> = (700..710).map(|fire| (fire, true)).collect();
    want.push((720, false));
    assert_eq!(launches, want, "each alone, in order, the later one behind");
    assert_eq!(pending.out_of_order(), None);
}

/// Fires refused together for the pool's room, every process's fire held
/// with pages out past the pool ("kv_pages exhausted: wanted 1, 0
/// available"): what one lacks none may have, and alone some land. Where
/// the room stands still past the retry, nothing landed or given back and
/// nothing in flight that went before the refusal, they go again one by
/// one, each pipeline's in order, its later fire behind. A step in flight
/// since before the refusal (a long prefill, whose landing may give the
/// room) keeps the batch whole, going again whole each retry, its launches
/// one per step as without the cut; room that moves and never suffices cuts
/// it once its fires are refused past the planner's wait. Never while the
/// device's answer is out, nor for the rung's refusal or one fire alone.
#[test]
fn fires_refused_together_for_room_that_stands_go_again_one_by_one() {
    let refusal = |resource| {
        format!(
            "vm memory flush: {}",
            ::engine::error::Error::Exhausted {
                resource,
                wanted: 1,
                available: 0,
            }
        )
    };
    assert!(super::retire::refused_the_pool(3, &refusal("kv_pages")));
    assert!(super::retire::refused_the_pool(3, &refusal("chunks")));
    assert!(super::retire::refused_the_pool(
        3,
        &refusal("contiguous_chunks")
    ));
    assert!(!super::retire::refused_the_pool(
        3,
        &refusal("weight_chunks")
    ));
    assert!(!super::retire::refused_the_pool(1, &refusal("kv_pages")));
    assert!(!super::retire::refused_the_pool(
        3,
        &refusal(::engine::error::FIRE_RUNG)
    ));

    crate::rt::test_clock::start();
    let engine = 9_990;
    let (one, two) = (ProcessId::from_u128(0x51), ProcessId::from_u128(0x52));
    // Held now, refused since `refused_for` ago, no landing to come.
    let held_for_room = |refused_for: Duration| {
        let now = Instant::now();
        let mut batch = held_batch(
            [
                held_fire(801, one),
                held_fire(802, two),
                held_fire(803, one),
            ],
            vec![queued_fire(804, one)],
            true,
        );
        for request in &mut batch.requests {
            request.held_since = Some(now - refused_for);
        }
        batch.for_room = true;
        batch.held_at = Some(now);
        batch
    };
    let launches = |pending: &PendingQueue| -> Vec<(u64, bool)> {
        pending
            .iter()
            .filter_map(|item| match item {
                QueuedItem::Launch(launch) => Some((launch.request.logical_fire_id, launch.solo)),
                _ => None,
            })
            .collect()
    };

    // The room stands: cut once the retry passed, never before.
    let mut held = vec![held_for_room(Duration::ZERO)];
    let mut pending = PendingQueue::default();
    assert!(!BatchScheduler::release_held(
        &mut held,
        &mut pending,
        engine,
        None
    ));
    crate::rt::test_clock::advance(super::ROOM_RETRY);
    assert!(
        !super::retire::cut_for_room(&held[0], None, true),
        "not while the device is asked"
    );
    assert!(BatchScheduler::release_held(
        &mut held,
        &mut pending,
        engine,
        None
    ));
    assert!(held.is_empty());
    assert_eq!(
        launches(&pending),
        [(801, true), (802, true), (803, true), (804, false)],
        "each alone, each pipeline's in order, its later one behind"
    );
    assert_eq!(fires_by_pipeline(&pending)[&one], [801, 803, 804]);
    assert_eq!(pending.out_of_order(), None);

    // A step in flight since before the refusal, 200 ms on: whole, every
    // retry, its launches one per step as without the cut.
    let batch = held_for_room(Duration::ZERO);
    let sent = Instant::now() - Duration::from_millis(1);
    let mut held = vec![batch];
    crate::rt::test_clock::advance(Duration::from_millis(200));
    assert!(!super::retire::cut_for_room(&held[0], Some(sent), false));
    let mut pending = PendingQueue::default();
    assert!(BatchScheduler::release_held(
        &mut held,
        &mut pending,
        engine,
        Some(sent)
    ));
    assert_eq!(
        launches(&pending),
        [(801, false), (802, false), (803, false), (804, false)],
        "whole: one launch for the step, as without the cut"
    );
    // A step sent after the refusal holds nothing back.
    let mut held = vec![held_for_room(Duration::ZERO)];
    crate::rt::test_clock::advance(super::ROOM_RETRY);
    assert!(super::retire::cut_for_room(
        &held[0],
        Some(Instant::now()),
        false
    ));
    held.clear();

    // Room that moves and never suffices: landings each time, whole until
    // its fires are refused past the planner's wait, then cut once.
    let moving = |refused_for| {
        let mut batch = held_for_room(refused_for);
        batch.room_after = Some(0);
        batch
    };
    let waits = Duration::from_millis(100);
    assert!(!super::retire::cut_for_room(&moving(waits), None, false));
    let long = moving(crate::planner::HELD_WHILE);
    assert!(super::retire::cut_for_room(&long, None, false));
    assert!(
        !super::retire::cut_for_room(&long, None, true),
        "not while the device is asked"
    );
    let mut held = vec![long];
    let mut pending = PendingQueue::default();
    assert!(BatchScheduler::release_held(
        &mut held,
        &mut pending,
        engine,
        None
    ));
    assert!(launches(&pending).iter().take(3).all(|&(_, solo)| solo));
    assert_eq!(pending.out_of_order(), None);

    // Refused the rung, or alone: not this cut.
    let mut rung = held_for_room(crate::planner::HELD_WHILE);
    rung.for_room = false;
    assert!(!super::retire::cut_for_room(&rung, None, false));
    let mut alone = held_for_room(crate::planner::HELD_WHILE);
    alone.requests.truncate(1);
    assert!(!super::retire::cut_for_room(&alone, None, false));
    crate::rt::test_clock::stop();
}

/// The engine refuses `requests`, fired together, with `why`, for `placement`.
#[allow(clippy::vec_box, reason = "as the queues hold them")]
fn refused(
    requests: Vec<Box<PendingRequest>>,
    why: &str,
    placement: &[u32],
    held: &mut Vec<HeldForPlacement>,
    engine: EngineId,
) {
    let lanes: Vec<::engine::Lane> = requests
        .iter()
        .flat_map(|request| request.request.lanes.iter().map(|shell| shell.lane.clone()))
        .collect();
    let member_lanes: Vec<u32> = (0..=requests.len() as u32).collect();
    let step = crate::engine::StepFire {
        fire_stamps: Vec::new(),
        lane_sets: Vec::new(),
        shapes: None,
        submission: ::engine::Step {
            lanes,
            attachments: Vec::new(),
            media: Vec::new(),
            voxels: Vec::new(),
            shape: None,
        },
        terminal_cells: Vec::new(),
        completions: requests.iter().map(|r| r.completion.clone()).collect(),
        member_lanes,
        instances: requests.iter().map(|r| r.instance_id).collect(),
        pipelines: requests.iter().map(|r| r.pipeline_id).collect(),
    };
    let mut flying = VecDeque::from([PendingLaunchBatch {
        id: 0,
        state: LaunchState::Failed(why.to_string()),
        batch_size: requests.len() as u64,
        total_tokens: requests.len(),
        requests,
        started: Instant::now(),
        placement: placement.to_vec(),
        unfired: vec![step],
        behind: Vec::new(),
        wave_slot: ::engine::wire::WaveSlot(0),
        step_lanes: Vec::new(),
    }]);
    assert!(BatchScheduler::retire_ready_launches(
        &mut flying,
        &mut HashMap::new(),
        &Arc::new(SchedulerStats::default()),
        &mut CohortScheduler::new(1, 1, 1, 1),
        held,
        engine,
    ));
}

/// What [`BatchScheduler::release_held`] sends of `held`, in order.
fn sent_again(held: &mut Vec<HeldForPlacement>, engine: EngineId) -> Vec<QueuedLaunch> {
    let mut pending = PendingQueue::default();
    BatchScheduler::release_held(held, &mut pending, engine, None);
    let mut launches = Vec::new();
    while let Some(item) = pending.pop_front() {
        if let QueuedItem::Launch(launch) = item {
            launches.push(launch);
        }
    }
    launches
}

/// Two fires the engine refuses for where their state lies go again once
/// together, then one by one; the one it still refuses alone fails by name,
/// and nothing of it is held.
#[test]
fn a_fire_refused_twice_for_where_state_lies_fails_by_name() {
    let engine = 9_988;
    let why = "impossible submission: chunk 7 lies in the carve";
    let pipelines = [ProcessId::from_u128(0xa0), ProcessId::from_u128(0xa1)];
    let requests: Vec<_> = (pipelines.iter().zip(950..))
        .map(|(&pipeline, fire)| held_fire(fire, pipeline))
        .collect();
    let told: Vec<_> = requests.iter().map(|r| r.completion.clone()).collect();
    let mut held = Vec::new();
    refused(requests, why, &[7], &mut held, engine);
    let again = sent_again(&mut held, engine);
    assert_eq!(again.len(), 2);
    assert!(again.iter().all(|launch| !launch.solo), "together, once");
    let requests = again.into_iter().map(QueuedLaunch::into_request).collect();
    refused(requests, why, &[7], &mut held, engine);
    let mut alone = sent_again(&mut held, engine);
    assert_eq!(alone.len(), 2);
    assert!(alone.iter().all(|launch| launch.solo), "then one by one");
    assert!(told.iter().all(|completion| !completion.is_settled()));
    refused(
        vec![alone.remove(0).into_request()],
        why,
        &[7],
        &mut held,
        engine,
    );
    assert!(held.is_empty(), "nothing waits for a move no one makes");
    let error = futures::FutureExt::now_or_never(told[0].clone())
        .expect("it ends")
        .expect_err("it fails");
    assert!(error.to_string().contains(why), "{error}");
    assert!(!told[1].is_settled(), "the other goes on");
}

/// Pages out past the pool's total, every process's fire held: three fires
/// of three processes refused together ("kv_pages exhausted: wanted 1, 0
/// available") go again one by one once the room stood, and each, refused
/// alone, tells the planner so with the engine's word. Refused alone, each
/// stays alone until it lands: released again they go one by one still,
/// never riding together to be refused together, and the three refusals
/// alone stand together, as the planner's end by name of a held fire needs.
/// The batch's own refusal was no fire's own.
#[test]
fn fires_cut_and_refused_alone_stay_alone_until_they_land() {
    let engine = 9_989;
    let model = crate::store::registry::register_model(16, &[8], &[4]);
    let planner = Arc::new(crate::planner::ResidencyPlanner::new(Arc::new(
        crate::planner::RegistryPool::new(model, 0, false),
    )));
    crate::planner::set_test_planner(0, engine, Some(planner.clone()));
    let pids: Vec<ProcessId> = (0..3).map(|n| ProcessId::from_u128(0x90 + n)).collect();
    for &pid in &pids {
        planner.register(pid);
    }
    let why = format!(
        "vm memory flush: {}",
        ::engine::error::Error::Exhausted {
            resource: "kv_pages",
            wanted: 1,
            available: 0,
        }
    );

    crate::rt::test_clock::start();
    let mut held = Vec::new();
    let together = pids
        .iter()
        .zip(900..)
        .map(|(&pid, fire)| held_fire_of(fire, ProcessId::from_u128(u128::from(fire)), pid))
        .collect();
    refused(together, &why, &[], &mut held, engine);
    assert!(
        pids.iter().all(|&pid| planner.refused_alone(pid) == 0),
        "refused together: no fire's own"
    );
    crate::rt::test_clock::advance(super::ROOM_RETRY);
    let cut = sent_again(&mut held, engine);
    assert_eq!(cut.len(), 3);
    assert!(
        cut.iter().all(|launch| launch.solo),
        "the room stood: one by one"
    );

    // Each fired alone, each refused alone: the planner hears it.
    for launch in cut {
        refused(vec![launch.into_request()], &why, &[], &mut held, engine);
    }
    assert!(
        pids.iter().all(|&pid| planner.refused_alone(pid) == 1),
        "each refused alone, told so"
    );
    crate::rt::test_clock::advance(super::ROOM_RETRY);
    let again = sent_again(&mut held, engine);
    assert_eq!(again.len(), 3);
    assert!(
        again.iter().all(|launch| launch.solo),
        "refused alone, each goes alone again"
    );
    assert!(
        pids.iter().all(|&pid| planner.refused_alone(pid) == 1),
        "the three refusals alone stand together"
    );
    crate::rt::test_clock::stop();
    crate::planner::set_test_planner(0, engine, None);
}

/// The engine takes one launch and refuses the next, and both answers stand
/// before the scheduler looks: whichever is read first, the fires it took are
/// not failed while it runs them, nor the refused ones waited for. An answer
/// no batch waits for is nobody's.
#[test]
fn answers_that_stand_together_reach_their_own_batches() {
    let mut replies = LaneReplies::default();
    let batch = |id| PendingLaunchBatch {
        id,
        state: LaunchState::Posted,
        batch_size: 0,
        total_tokens: 0,
        requests: Vec::new(),
        started: Instant::now(),
        placement: Vec::new(),
        unfired: Vec::new(),
        behind: Vec::new(),
        wave_slot: ::engine::wire::WaveSlot(0),
        step_lanes: Vec::new(),
    };
    let mut flying = VecDeque::new();
    let (taken, answer) = tokio::sync::oneshot::channel();
    flying.push_back(batch(replies.post_launch(answer)));
    assert!(replies.try_next().is_none());
    // The second is posted, and both are answered in order, before a look.
    let (refused, answer) = tokio::sync::oneshot::channel();
    flying.push_back(batch(replies.post_launch(answer)));
    assert!(taken.send(Ok(SubmissionCompletion::ready())).is_ok());
    assert!(refused.send(Err("no room".to_string().into())).is_ok());
    let (rollback, _items) = sched_channel();
    let read = |reply, flying: &mut VecDeque<PendingLaunchBatch>| {
        BatchScheduler::apply_lane_reply(
            reply,
            flying,
            &mut HashMap::new(),
            &mut InFlightControls::default(),
            &mut CohortScheduler::new(1, 1, 1, 1),
            &rollback,
        );
    };
    while let Some(reply) = replies.try_next() {
        read(reply, &mut flying);
    }
    assert!(
        matches!(flying[0].state, LaunchState::Accepted(_)),
        "the fires the engine took are failed"
    );
    assert!(matches!(&flying[1].state, LaunchState::Failed(why) if why == "no room"));

    flying.push_back(batch(7));
    let result = Err("another's".to_string().into());
    read(LaneReply::Launch { id: 6, result }, &mut flying);
    assert!(matches!(flying[2].state, LaunchState::Posted));
}

/// A step the card runs keeps its chat's pages, its state's slots and its
/// result cell until it lands, though the launch after it is refused, both
/// answers stand before the scheduler looks, and its chat has let go of all.
#[test]
fn a_running_step_keeps_its_room_whatever_the_next_one_is_told() {
    use crate::store::kv::working_set::KvWorkingSet;
    use crate::store::kv::write::PageCommit;
    let model = crate::store::registry::register_model(16, &[8], &[4]);
    let stores = crate::store::registry::get(model, 0);
    let kv = |of: &mut dyn FnMut(&mut crate::store::kv::KvStore)| {
        crate::store::registry::with_kv_lock(&stores.kv, "test", |kv| of(kv));
    };
    // A fire that writes three pages of a set and one state record.
    let mut fire = None;
    kv(&mut |kv| {
        let ws = kv.create_working_set();
        let indexes: Vec<u64> = kv.reserve(ws, 3).unwrap().collect();
        let mut granted = kv.reserve_device_pages(3).unwrap();
        let prepared = kv.prepare_write_reserved(ws, &indexes, &mut granted);
        let commit = || PageCommit {
            token_hashes: Vec::new(),
            page_hash: None,
        };
        let commits: Vec<PageCommit> = (0..3).map(|_| commit()).collect();
        let seq = kv.publish_prepared(prepared.unwrap(), &commits).unwrap();
        fire = Some((ws, [seq, kv.begin_fire()]));
    });
    let (ws, seqs) = fire.unwrap();
    let set = KvWorkingSet::new(model, 0, ws, 16);
    let lease = set.fire_lease().unwrap();
    let (state, touch) = {
        let mut rs = stores.rs.lock().unwrap();
        let state = rs.create_working_set(crate::store::rs::RsGeometry {
            state_size: 4096,
            buffer_page_tokens: 4,
        });
        let prepared = rs.prepare_group(state, true, false, None, None, None);
        (state, rs.publish_prepared(prepared.unwrap()).unwrap())
    };
    let (runs, next) = (refused_request(1), refused_request(2));
    // What its pipeline hangs on its landing, and the step's own hold.
    let landing = runs.completion.clone();
    let cell = landing.terminal_cell_ptr();
    let settles = stores.clone();
    landing.on_settled(move || {
        crate::store::registry::with_kv_lock(&settles.kv, "test", |kv| {
            seqs.into_iter().for_each(|seq| kv.settle(seq));
        });
        settles.rs.lock().unwrap().settle(touch);
        drop(lease);
    });
    set.release();
    stores.rs.lock().unwrap().release_working_set(state);

    let mut replies = LaneReplies::default();
    let batch = |id, request| PendingLaunchBatch {
        id,
        state: LaunchState::Posted,
        batch_size: 1,
        total_tokens: 1,
        requests: vec![request],
        started: Instant::now(),
        placement: Vec::new(),
        unfired: Vec::new(),
        behind: Vec::new(),
        wave_slot: ::engine::wire::WaveSlot(0),
        step_lanes: Vec::new(),
    };
    let mut flying = VecDeque::new();
    let (taken, answer) = tokio::sync::oneshot::channel();
    flying.push_back(batch(replies.post_launch(answer), runs));
    assert!(replies.try_next().is_none());
    let (refused, answer) = tokio::sync::oneshot::channel();
    flying.push_back(batch(replies.post_launch(answer), next));
    let broker = crate::engine::CompletionBroker::new();
    assert!(taken.send(Ok(broker.submission_completion(1))).is_ok());
    let why = "vm memory flush: kv_pages exhausted: wanted 1, 0 available";
    assert!(refused.send(Err(why.to_string().into())).is_ok());
    let (rollback, _items) = sched_channel();
    let mut held = Vec::new();
    while let Some(reply) = replies.try_next() {
        BatchScheduler::apply_lane_reply(
            reply,
            &mut flying,
            &mut HashMap::new(),
            &mut InFlightControls::default(),
            &mut CohortScheduler::new(1, 1, 1, 1),
            &rollback,
        );
    }
    BatchScheduler::retire_ready_launches(
        &mut flying,
        &mut HashMap::new(),
        &Arc::new(SchedulerStats::default()),
        &mut CohortScheduler::new(1, 1, 1, 1),
        &mut held,
        9_978,
    );
    let free = || {
        let mut pages = 0;
        kv(&mut |kv| pages = kv.available_pages());
        (pages, stores.rs.lock().unwrap().available().slots)
    };
    let others: Vec<_> = (0..64)
        .map(|_| crate::engine::WorkItemCompletion::new(1, 0))
        .collect();
    let cell_had = others
        .iter()
        .any(|other| Arc::ptr_eq(&other.terminal_cell_ptr().0, &cell.0));
    assert_eq!(
        (free(), cell_had),
        ((5, 3), false),
        "(free pages and slots, its cell another's) while the step runs"
    );
    drop(flying);
    landing.reject("it lands, its chat gone");
    assert_eq!(free(), (8, 4));
}
