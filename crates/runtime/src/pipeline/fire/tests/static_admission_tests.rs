use super::*;
use crate::pipeline::channel::ChannelCell;
use eta_ir::container::ChannelDecl;
use eta_ir::types::{Dtype, Shape};

fn channel(role: HostRole, capacity: u32, seeded: bool) -> Arc<Mutex<ChannelCell>> {
    let mut cell = ChannelCell::new(vec![1], Dtype::U32, capacity);
    cell.bind(&ChannelDecl {
        shape: Shape::new(&[1]).expect("a one-element cell"),
        dtype: eta_ir::container::ChanDType::Concrete(Dtype::U32),
        capacity,
        host_role: role,
        seeded,
    });
    Arc::new(Mutex::new(cell))
}

fn slot(cells: &[Arc<Mutex<ChannelCell>>], accesses: &[(bool, bool)]) -> SlotAccess {
    SlotAccess {
        cells: cells.to_vec(),
        accesses: accesses.to_vec(),
    }
}

#[test]
fn admission_every_case() {
    a_reader_ring_too_small_for_the_frames_writes_is_refused();
    two_passes_putting_one_ring_get_distinct_cells_in_dispatch_order();
}

/// A channel is its process's: two passes of the process put one device
/// ring, each a fire of its own lane, and the engine picks each put's
/// cell from the ring's cursor as it builds the step. In each way the
/// fire that reserved later can reach the engine first, the two get
/// distinct cells, in the order they are dispatched, with no rule about
/// the order they reserved in.
fn two_passes_putting_one_ring_get_distinct_cells_in_dispatch_order() {
    use crate::scheduler::worker::PendingRequest;
    type Submissions = Vec<Vec<Vec<u64>>>;
    // Each case as the submissions it dispatches, each a list of waves of
    // the fires' instances: 1 reserved first, 2 second.
    let cases: [(&str, Submissions); 7] = [
        ("in reservation order", vec![vec![vec![1, 2]]]),
        (
            "the seal leaves the earlier frame for later",
            vec![vec![vec![2]], vec![vec![1]]],
        ),
        ("a held prompt waits a wave", vec![vec![vec![2], vec![1]]]),
        (
            "the earlier lane stands later in the wave",
            vec![vec![vec![2, 1]]],
        ),
        (
            "a boundary falls between them",
            vec![vec![vec![2]], vec![vec![1]]],
        ),
        (
            "the later is a rider ahead of the framed",
            vec![vec![vec![2]], vec![vec![1]]],
        ),
        (
            "the later is framed ahead of a rider",
            vec![vec![vec![2]], vec![vec![1]]],
        ),
    ];
    let limits = crate::engine::SchedulerLimits {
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
    };
    for (case, submissions) in cases {
        let ring = channel(HostRole::None, 4, false);
        let cells: BoundCells = vec![Arc::clone(&ring)];
        let id = ring.lock().unwrap().global_id;
        let reservations = [
            TicketReservation::new(&cells, &[(false, true)]),
            TicketReservation::new(&cells, &[(false, true)]),
        ];
        let fire = |instance: u64| {
            let mut request = crate::engine::FireRequest::one(crate::engine::fire::lane_of(
                0,
                vec![instance as u32],
                0,
                vec![instance as u32],
            ));
            request.single_token_mode = true;
            reservations[instance as usize - 1].apply_to(&mut request);
            assert_eq!(
                request.ring_moves,
                [crate::engine::fire::RingMove {
                    channel: id,
                    takes: false,
                    puts: true,
                }],
                "the fire carries the end it moves and no place"
            );
            Box::new(PendingRequest {
                queued: std::time::Instant::now(),
                lora_program: false,
                logical_fire_id: instance,
                request,
                instance_id: ::engine::InstanceId(instance),
                completion: crate::engine::WorkItemCompletion::new(instance, 0),
                process_id: Some(uuid::Uuid::from_u128(1)),
                pipeline_id: Some(uuid::Uuid::from_u128(u128::from(instance))),
                frame: None,
                room_held: None,
                behind_held: None,
                placement_refused: false,
                held_since: None,
                give_back: None,
            })
        };
        // The engine's ring cursor, moved by each put as it builds a step.
        let mut cursor = 0u64;
        let mut cells_of = std::collections::BTreeMap::new();
        let mut dispatched = Vec::new();
        for waves in submissions {
            let waves = waves
                .into_iter()
                .map(|wave| wave.into_iter().map(fire).collect())
                .collect();
            let (frame, _) = crate::scheduler::batch::build_frame_submission(
                waves,
                limits,
                16,
                &crate::scheduler::stats::SchedulerStats::default(),
            );
            for step in &frame.steps {
                let before = cursor;
                for instance in &step.instances {
                    cells_of.insert(instance.0, cursor);
                    cursor += 1;
                    dispatched.push(instance.0);
                }
                assert!(cursor - before <= 1, "{case}: one put of the ring a step");
            }
        }
        let cells: Vec<u64> = dispatched.iter().map(|fire| cells_of[fire]).collect();
        assert_eq!(cells, [0, 1], "{case}: distinct cells in dispatch order");
        assert_eq!(ring.lock().unwrap().device_ring_backlog(), 2, "{case}");
        for reservation in reservations {
            reservation.commit();
        }
    }
}

fn a_reader_ring_too_small_for_the_frames_writes_is_refused() {
    let reader = channel(HostRole::Reader, 1, false);
    let slots = [
        slot(std::slice::from_ref(&reader), &[(false, true)]),
        slot(std::slice::from_ref(&reader), &[(false, true)]),
    ];
    let refusal = prove_frame_admissible(2, &slots).expect_err("two writes, capacity one");
    assert!(
        refusal.contains("frame would need 2 reader cell(s)"),
        "{refusal}"
    );
    assert!(refusal.contains("2k-1 = 3"), "{refusal}");

    let roomy = channel(HostRole::Reader, 3, false);
    let ok = [
        slot(std::slice::from_ref(&roomy), &[(false, true)]),
        slot(std::slice::from_ref(&roomy), &[(false, true)]),
    ];
    assert_eq!(prove_frame_admissible(2, &ok), Ok(()));
}

/// A pass whose voxels can never fit a fire of its class (one clip past the
/// class's rows, or its clips together) is refused led by `[never_fits] `,
/// its text kept: the request is too large for this deployment, the
/// client's to shrink, however the text is wrapped on the way.
#[test]
fn a_pass_of_voxels_past_its_class_is_refused_as_never_fitting() {
    let word = 0x10;
    let classes = poem_ir::LaneClasses {
        mask: 0xff,
        classes: vec![poem_ir::LaneClass {
            words: vec![word],
            reads_kv: false,
            reads_state: false,
            recordless: false,
            pageless: false,
            frames: None,
            embeds: false,
            wide: false,
            outputs: Vec::new(),
            patch: None,
            voxel_rows: Some(1000),
            positions: None,
            positions_less: None,
            tokens: None,
            most: None,
            whole: false,
            reads_out_whole: false,
            reaches: Vec::new(),
            fire_rows: None,
        }],
    };
    let pass = |clips: &[[u32; 3]]| {
        let mut lane = crate::engine::fire::lane_of(0, vec![0], 0, Vec::new());
        lane.lane.word = word;
        lane.lane.kv_less = true;
        let req = crate::engine::FireRequest {
            lanes: vec![lane],
            voxels: vec![::engine::fire::StepVoxels {
                lane: 0,
                clips: clips.to_vec(),
                payload: Vec::new(),
                input: 0,
            }],
            ..crate::engine::FireRequest::default()
        };
        admit_pass_voxels(&req, &classes)
    };
    assert_eq!(pass(&[[1, 10, 30]]), Ok(()));
    let one = pass(&[[1, 40, 30]]).unwrap_err();
    assert!(
        one.starts_with(
            "[never_fits] pipeline: lane 0's indivisible voxel clip [1, 40, 30] of 1200 \
             rows exceeds the 1000"
        ),
        "{one}"
    );
    let together = pass(&[[1, 20, 30], [1, 20, 30]]).unwrap_err();
    assert!(
        together
            .starts_with("[never_fits] pipeline: pass carries 1200 voxel rows, exceeding the 1000"),
        "{together}"
    );
}

/// A lane past the learned position table its class reads is refused with the
/// table's length, though the engine's context would hold it: Whisper's
/// decoder reads 448 rows beside a memory of 1500, which reads none.
#[test]
fn a_lane_past_its_position_table_is_refused_by_its_length() {
    let class = |word: u64, positions: Option<u32>| poem_ir::LaneClass {
        words: vec![word],
        reads_kv: true,
        reads_state: false,
        recordless: false,
        pageless: false,
        frames: None,
        embeds: true,
        wide: false,
        outputs: Vec::new(),
        patch: None,
        voxel_rows: None,
        positions,
        positions_less: None,
        tokens: None,
        most: None,
        whole: false,
        reads_out_whole: false,
        reaches: Vec::new(),
        fire_rows: None,
    };
    let classes = poem_ir::LaneClasses {
        mask: 0xff,
        classes: vec![class(1, Some(448)), class(2, None)],
    };
    let pass = |word: u64, held: u32, rows: usize, positions: Vec<u32>| {
        let mut lane = crate::engine::fire::lane_of(0, vec![0; rows], held, Vec::new());
        lane.lane.word = word;
        lane.lane.positions = positions;
        let req = crate::engine::FireRequest {
            lanes: vec![lane],
            ..crate::engine::FireRequest::default()
        };
        admit_pass_positions(&req, &classes, |at| req.lanes[at].kv.held, |_, _| None)
    };
    assert_eq!(pass(2, 0, 1500, Vec::new()), Ok(()));
    assert_eq!(pass(1, 0, 448, Vec::new()), Ok(()));
    assert_eq!(pass(1, 447, 1, Vec::new()), Ok(()));
    for past in [
        pass(1, 0, 449, Vec::new()),
        pass(1, 448, 1, Vec::new()),
        pass(1, 0, 1, vec![448]),
    ] {
        assert_eq!(
            past.unwrap_err(),
            "[context_length_exceeded] pipeline: lane 0 would hold 449 tokens, past the 448 its \
             model has positions for; send fewer tokens"
        );
    }
}

/// A lane is held to the table its own reading looks up, in a program with
/// lanes that read none: FLUX's CLIP holds 77 beside a T5 prompt of 512,
/// Kokoro's PLBERT 512 beside its text convolutions, whatever context its
/// operator states.
#[test]
fn a_program_s_lanes_are_held_to_the_tables_they_read() {
    use poem_compiler::{Budget, Budgets, DeviceProfile, VoxelLadder, compile_axes};
    for (stem, tabled, rows, free) in [
        ("flux", "clip", 77, "text"),
        ("kokoro", "plbert", 512, "text_conv"),
    ] {
        let name = format!("{stem}-bf16-kv-bf16");
        let deployed = poem_compiler::catalog::deployment(&name).expect("it is listed");
        let trace = deployed
            .try_trace(poem_ir::Platform::Cuda)
            .expect("it traces");
        let budgets = Budgets::of(Budget::new(4, 4096)).with_voxels(VoxelLadder::new(65536, 4));
        let compiled = compile_axes(&trace, &budgets, &DeviceProfile::default()).unwrap();
        let classes = poem_exec::feeds::lane_classes(&trace, &compiled, &[]);
        let pass = |reading: &str, rows: usize| {
            let mut lane = crate::engine::fire::lane_of(0, vec![0; rows], 0, Vec::new());
            let request = poem_ir::Request::new(rows as u32, false).switched("reading", reading);
            lane.lane.word = trace.facts.word(&request);
            assert!(
                classes.of(lane.lane.word).is_some(),
                "{stem} runs {reading}"
            );
            let req = crate::engine::FireRequest {
                lanes: vec![lane],
                ..crate::engine::FireRequest::default()
            };
            admit_pass_positions(&req, &classes, |_| 0, |_, _| None)
        };
        assert_eq!(pass(tabled, rows), Ok(()), "{stem}");
        assert_eq!(pass(free, rows.max(511) + 1), Ok(()), "{stem}");
        let refused = pass(tabled, rows + 1).expect_err(stem);
        assert!(
            refused.starts_with("[context_length_exceeded]")
                && refused.contains(&format!("past the {rows} its model has positions for")),
            "{refused}"
        );
        // (FLUX's T5 reads no table: its program states the most it reads)
        if stem == "flux" {
            let refused = pass(free, 513).expect_err(stem);
            assert!(
                refused.contains("past the 512 its model reads"),
                "{refused}"
            );
        }
    }
}

/// A drafting lane reads out every row it brings, where its draft head reads
/// a row's position and slot beside the row read out; one that drafts
/// nothing reads out what it likes.
#[test]
fn a_drafting_lane_reading_out_its_last_row_alone_is_refused() {
    use crate::engine::fire::lane_of;
    use ::engine::Readout;
    use poem_compiler::{Budget, Budgets, DeviceProfile, compile_axes};
    let source = poem::star::Source::dir(poem_compiler::catalog::models_dir());
    let args = poem::Args::parse(["size=d0p8b", "drafter=mtp"]).expect("the arguments parse");
    let program =
        poem::star::Program::open_with_args(&source, "qwen35.poem", &args).expect("it opens");
    let knobs = poem::star::Knobs {
        parts: Some(["mtp".to_string()].into()),
        ..poem::star::Knobs::default()
    };
    let trace = program
        .trace("qwen35", poem_ir::Platform::Cuda, &knobs)
        .expect("it traces");
    let budgets = Budgets::of(Budget::new(4, 64));
    let compiled = compile_axes(&trace, &budgets, &DeviceProfile::default()).unwrap();
    let classes = poem_exec::feeds::lane_classes(&trace, &compiled, &[]);
    let pass = |drafts: bool, readout: Readout| {
        let mut lane = lane_of(0, vec![0; 3], 0, Vec::new());
        let request = poem_ir::Request::new(3, false).drafting(drafts);
        lane.lane.word = trace.facts.word(&request);
        lane.lane.readout = readout;
        let req = crate::engine::FireRequest {
            lanes: vec![lane],
            ..crate::engine::FireRequest::default()
        };
        admit_pass_readouts(&req, &classes)
    };
    assert_eq!(pass(false, Readout::Last), Ok(()));
    assert_eq!(pass(true, Readout::Rows(vec![0, 1, 2])), Ok(()));
    assert_eq!(
        pass(true, Readout::Last).unwrap_err(),
        "pipeline: lane 0 drafts after each of its 3 rows and reads out 1; read out every row \
         of a pass that drafts"
    );
}

/// A pass that reads its drafts is never cut, and its rows are its tokens'
/// all the same, so a later prompt finds them; one that reads its scores is
/// neither.
#[test]
fn a_drafting_pass_s_rows_are_named_by_its_tokens() {
    use poem_ir::Builtin;
    let decl = |readout: bool| poem_ir::OutputDecl {
        name: "out".into(),
        axis: poem_ir::InputAxis::Row,
        width: 4,
        dtype: poem_ir::Dtype::I32,
        layers: 0,
        readout,
        tail: 0,
        planes: Vec::new(),
    };
    assert_eq!(Switched::reads(&decl(true), &[]), (false, false));
    assert_eq!(
        Switched::reads(&decl(true), &[Builtin::Drafts]),
        (true, false)
    );
    assert_eq!(
        Switched::reads(&decl(false), &[Builtin::Scores]),
        (true, true)
    );
}
