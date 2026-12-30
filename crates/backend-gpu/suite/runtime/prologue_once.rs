//! A step refused some of its lanes is submitted again without them, and
//! the passes beside them run their prologues once over both submissions:
//! a prologue taking a host-written cell takes one. A step whose only lane
//! is refused holds no prologue back, and the next instance's step runs
//! its own. A pass whose retry the runtime drops holds back no later pass
//! of its instance, nor does a step refused before it took the prologues
//! run ahead for it. A lane the engine refuses past the vocabulary, after
//! the prologues ran ahead, holds the passes beside it all the same.

use engine::Engine;
use engine::fire::{Attachment, FrameSubmission, Lane, Readout, Step};
use engine::program::{BindExtents, InstanceBinding, InstanceId};
use engine::{ChannelId, ScratchPlace};
use eta_ir::container::{ChanDType, ChannelDecl, HostRole, StageProgram, TraceContainer};
use eta_ir::op::Op;
use eta_ir::registry::{GeometryClass, Stage};
use eta_ir::types::{Dtype as EtaDtype, Shape};
use poem::Request;

use super::outputs::{Loaded, Rows, VOCAB, channel, loaded, registration_of};
use super::slots::Slots;

/// The host-written channel each prologue takes a cell of.
const TAKEN: u32 = 0;
/// The host-read channel each prologue puts one on.
const PUT: u32 = 1;
/// Cells published on it ahead of the steps.
const CELLS: u32 = 8;

const EXTENTS: BindExtents = BindExtents {
    row_count: 1,
    token_count: 1,
    sampled_rows: 1,
    query_len: 1,
    key_len: 1,
};

/// A prologue taking a cell of a host-written channel and putting the
/// cell's value on a host-read one: each run moves the written channel's
/// head by one, and leaves one cell to read.
fn taking_prologue() -> TraceContainer {
    let decl = |host_role| ChannelDecl {
        shape: Shape::vector(1),
        dtype: ChanDType::Concrete(EtaDtype::I32),
        capacity: CELLS,
        host_role,
        seeded: false,
    };
    TraceContainer {
        names: Vec::new(),
        channels: vec![decl(HostRole::Writer), decl(HostRole::Reader)],
        ports: Vec::new(),
        stages: vec![StageProgram {
            stage: Stage::Prologue,
            ops: vec![
                Op::ChanTake(TAKEN),
                Op::ChanPut {
                    chan: PUT,
                    value: 0,
                },
            ],
        }],
        externs: Vec::new(),
        inputs: Vec::new(),
    }
}

struct Rig {
    loaded: Loaded,
    slots: Slots,
    program: engine::program::ProgramId,
    /// The cells read off each instance's host-read channel so far.
    seen: std::collections::BTreeMap<InstanceId, u64>,
}

impl Rig {
    fn new(tag: &str) -> Option<Rig> {
        let mut loaded = loaded(tag, &Rows)?;
        let program = engine::Programs::register(
            &mut loaded.engine,
            &registration_of(&[], taking_prologue(), 0x0f1e),
        )
        .expect("the prologue registers");
        let chunks = &loaded.caps.caps.chunks;
        let slots = Slots::of(chunks, chunks.segment_chunks - 1, chunks.segment_chunks - 2);
        Some(Rig {
            loaded,
            slots,
            program,
            seen: Default::default(),
        })
    }

    /// An instance of the taking prologue over channels from `first`,
    /// `CELLS` cells published to it.
    fn bind(&mut self, first: u64) -> InstanceId {
        let engine = &mut self.loaded.engine;
        let channels: Vec<ChannelId> = [HostRole::Writer, HostRole::Reader]
            .into_iter()
            .enumerate()
            .map(|(at, host_role)| {
                let id = ChannelId(first + at as u64);
                self.slots.register(
                    engine,
                    channel(id, vec![1], EtaDtype::I32, host_role, CELLS),
                );
                id
            })
            .collect();
        let binding = InstanceBinding {
            program: self.program,
            channels: channels.clone(),
            geometry: GeometryClass::Host,
            extents: EXTENTS,
            ..InstanceBinding::default()
        };
        let binding = self.slots.binding(engine, binding, &channels);
        let instance = engine::Programs::bind(engine, &binding)
            .expect("the instance binds")
            .id;
        for cell in 0..CELLS as i32 {
            assert!(
                engine::Channels::publish(engine, instance, TAKEN, &cell.to_le_bytes())
                    .expect("publishes"),
                "cell {cell} has room"
            );
        }
        instance
    }

    /// How many times `instance`'s prologue has run: the cells it put, read
    /// off its host-read channel.
    fn taken(&mut self, instance: InstanceId) -> u64 {
        let engine = &mut self.loaded.engine;
        let seen = self.seen.entry(instance).or_default();
        while engine::Channels::take(engine, instance, PUT)
            .expect("the channel reads")
            .is_some()
        {
            *seen += 1;
        }
        *seen
    }

    /// A step of one token a lane, each `(slot, instance, routed)`: a lane
    /// routed to an adapter, on this load that corrects nothing, is refused
    /// alone.
    fn step(&self, token: u32, lanes: &[(u32, InstanceId, bool)]) -> Step {
        let word = self.loaded.trace.facts.word(&Request::new(1, false));
        Step {
            lanes: (lanes.iter())
                .map(|&(slot, _, routed)| Lane {
                    slot,
                    word,
                    tokens: vec![token],
                    readout: Readout::Last,
                    kv_less: true,
                    adapter: routed.then_some(0),
                    ..Lane::default()
                })
                .collect(),
            attachments: (lanes.iter().enumerate())
                .map(|(lane, &(_, instance, _))| Attachment {
                    lane: lane as u32,
                    lanes: 1,
                    instance,
                    adapter_only: false,
                    scratch: ScratchPlace::None,
                })
                .collect(),
            media: Vec::new(),
            voxels: Vec::new(),
            shape: None,
        }
    }

    fn fire(&mut self, step: Step) -> Result<(), engine::Error> {
        let mut ticket = self
            .loaded
            .engine
            .submit(&FrameSubmission::of(engine::fire::TOP_RUNG, step))?;
        self.loaded.engine.settle_frame(&mut ticket)?;
        Ok(())
    }
}

/// The lanes `refused` names.
fn lanes_of(refused: &engine::Error) -> Vec<u32> {
    match refused {
        engine::Error::Lanes(lanes) => lanes.iter().map(|fault| fault.lane).collect(),
        other => panic!("the refusal names its lanes, not the frame: {other}"),
    }
}

#[test]
fn a_pass_beside_a_refused_lane_runs_its_prologue_once() {
    let Some(mut rig) = Rig::new("prologue-once") else {
        return;
    };
    let (beside, refused) = (rig.bind(1 << 20), rig.bind((1 << 20) + 2));

    // Lane 1 is refused; lane 0 goes to the engine again alone.
    let fault = (rig.fire(rig.step(5, &[(0, beside, false), (1, refused, true)])))
        .expect_err("an adapted lane on a load that corrects nothing");
    assert_eq!(lanes_of(&fault), vec![1], "lane 1 alone is refused");
    (rig.fire(rig.step(5, &[(0, beside, false)]))).expect("the lane beside fires alone");
    assert_eq!(
        rig.taken(beside),
        1,
        "the pass beside the refused lane runs its prologue once over both submissions"
    );

    // A step whose only lane is refused holds nothing back: the next
    // instance's step runs its own prologue.
    let before = rig.taken(beside);
    let fault = (rig.fire(rig.step(5, &[(1, refused, true)])))
        .expect_err("an adapted lane on a load that corrects nothing");
    assert_eq!(lanes_of(&fault), vec![0]);
    (rig.fire(rig.step(5, &[(0, beside, false)]))).expect("the next step fires");
    assert_eq!(
        rig.taken(beside),
        before + 1,
        "the next step's prologue runs"
    );

    // The retry dropped: the instance's next pass runs its prologue.
    let before = rig.taken(beside);
    (rig.fire(rig.step(5, &[(0, beside, false), (1, refused, true)])))
        .expect_err("an adapted lane on a load that corrects nothing");
    (rig.fire(rig.step(6, &[(0, beside, false)]))).expect("the next pass fires");
    assert_eq!(
        rig.taken(beside),
        before + 2,
        "the refused step's prologue and the next pass's both run"
    );

    // Prologues run ahead (`resolve_step_control`) for a step refused
    // before it took them go with it: the next step runs its own.
    let before = rig.taken(beside);
    let ahead = rig.step(7, &[(0, beside, false)]);
    (rig.loaded
        .engine
        .resolve_step_control(&ahead, Default::default()))
    .expect("the prologue runs ahead");
    let mut past = rig.step(7, &[(0, beside, false)]);
    past.lanes.clear();
    past.attachments[0].lane = 3;
    assert!(rig.fire(past).is_err(), "lane 3 of none");
    (rig.fire(rig.step(8, &[(0, beside, false)]))).expect("the next step fires");
    assert_eq!(
        rig.taken(beside),
        before + 2,
        "the prologue run ahead and the next step's both run"
    );
    let _ = std::fs::remove_dir_all(&rig.loaded.dir);
}

/// A step whose prologues ran ahead (`resolve_step_control`, as a group's
/// program shard runs them) and whose lane past the vocabulary is refused by
/// name, at the engine's submit (the rest resolved and submitted again) or
/// faulted alone in its fire: the pass beside it runs its prologue once.
#[test]
fn a_pass_beside_a_lane_the_engine_refuses_runs_its_prologue_once() {
    let Some(mut rig) = Rig::new("prologue-refused") else {
        return;
    };
    let beside = rig.bind(1 << 20);
    let before = rig.taken(beside);
    let mut refused = rig.step(5, &[(0, beside, false), (1, beside, false)]);
    refused.attachments.truncate(1);
    refused.lanes[1].tokens = vec![VOCAB];
    (rig.loaded
        .engine
        .resolve_step_control(&refused, Default::default()))
    .expect("the prologue runs ahead");
    // The engine refuses the lane at its submit, or the fire faults it
    // alone and runs the rest: either way the pass beside runs once.
    if let Err(fault) = rig.fire(refused) {
        assert_eq!(
            lanes_of(&fault),
            vec![1],
            "the lane past the vocabulary alone is refused"
        );
        let rest = rig.step(5, &[(0, beside, false)]);
        (rig.loaded
            .engine
            .resolve_step_control(&rest, Default::default()))
        .expect("the rest resolves");
        rig.fire(rest).expect("the rest fires");
    }
    assert_eq!(
        rig.taken(beside),
        before + 1,
        "the pass beside the lane the engine refused runs its prologue once"
    );
    let _ = std::fs::remove_dir_all(&rig.loaded.dir);
}
