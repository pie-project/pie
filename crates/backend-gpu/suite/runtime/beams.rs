//! Three beams of one sequence, each fire continuing the parents its program
//! states, against the same three histories fired as plain lanes. A beam's
//! page is the device's to say: the fire is staged with the sequence's own
//! page in its place, one for all three, so a row written there, or a list
//! read before the device has reordered it, leaves a beam with another's
//! rows. The last fire's lists then answer for every row written.
//!
//! Told other parents than the histories follow, on purpose, the beams must
//! answer otherwise.

use engine::Engine;
use engine::channel::ChannelId;
use engine::fire::{Attachment, FrameSubmission, KvDelta, Lane, Readout, RsReset, Step};
use engine::program::{BindExtents, InstanceBinding, InstanceId, ScratchPlace};
use eta_ir::container::{
    ChanDType, ChannelDecl, HostRole, PortBinding, PortSource, StageProgram, TraceContainer,
};
use eta_ir::op::Op;
use eta_ir::registry::{GeometryClass, Port, Stage};
use eta_ir::types::{Dtype as EtaDtype, Shape};
use poem_compiler::testing::paired::{CASES, Case, Laid, VOCAB};

use super::behind::Suite;
use super::outputs::{channel, registration_of};
use super::slots::Slots;
use crate::backend;
use crate::paired::{BAR, Opened, PAGE, mixed, open};

const BEAMS: u32 = 3;
/// The prompt ends inside a page, which each beam then holds a copy of.
const PROMPT: u32 = PAGE + 4;
/// Each fire's parents. The rows run past the end of a page.
const PARENTS: &[[u32; BEAMS as usize]] = &[
    [0, 1, 2],
    [1, 1, 0],
    [2, 0, 1],
    [0, 0, 0],
    [0, 1, 2],
    [2, 2, 1],
    [1, 0, 2],
    [0, 2, 2],
    [2, 1, 0],
    [1, 1, 1],
    [0, 1, 2],
    [1, 2, 0],
    [0, 0, 2],
    [2, 1, 1],
    [1, 0, 0],
    [0, 2, 1],
];

/// A program that states each fire's tokens and parents off host channels.
fn program() -> TraceContainer {
    let decl = || ChannelDecl {
        shape: Shape::vector(BEAMS),
        dtype: ChanDType::Concrete(EtaDtype::U32),
        capacity: 2,
        host_role: HostRole::Writer,
        seeded: false,
    };
    let port = |port, source| PortBinding { port, source };
    TraceContainer {
        names: Vec::new(),
        channels: vec![decl(), decl()],
        ports: vec![
            port(Port::EmbedTokens, PortSource::Channel(0)),
            port(
                Port::EmbedIndptr,
                PortSource::Const {
                    dtype: EtaDtype::U32,
                    shape: Shape::vector(BEAMS + 1),
                    data: (0..=BEAMS).flat_map(u32::to_le_bytes).collect(),
                },
            ),
            port(Port::Parents, PortSource::Channel(1)),
        ],
        stages: vec![StageProgram {
            stage: Stage::Epilogue,
            ops: vec![Op::ChanTake(0), Op::ChanTake(1)],
        }],
        externs: Vec::new(),
        inputs: Vec::new(),
    }
}

fn bind(opened: &mut Opened<backend::Engine>) -> InstanceId {
    let engine = &mut opened.engine;
    // A chunk past the sets' for the program's tables, and one for its
    // channels, below those a fire's activation takes.
    let (facts, past) = (&opened.facts, opened.past);
    let act = facts.act_chunks.last().map_or(0, |&(_, chunks)| chunks);
    assert!(past + 2 + act <= facts.total_chunks, "no room for a guest");
    let segments = (past + 2).div_ceil(facts.segment_chunks.max(1));
    let pool = engine.pool().expect("the engine keeps a pool");
    pool.commit(segments.max(facts.segments.committed))
        .expect("the guest's segments commit");
    let mut slots = Slots::of(facts, past, past + 1);
    let program = engine::Programs::register(engine, &registration_of(&[], program(), 0xbea3))
        .expect("the program registers");
    let channels: Vec<ChannelId> = (0..2)
        .map(|at| {
            let id = ChannelId((1 << 21) + at);
            let decl = channel(id, vec![BEAMS], EtaDtype::U32, HostRole::Writer, 2);
            slots.register(engine, decl);
            id
        })
        .collect();
    let binding = InstanceBinding {
        program,
        channels: channels.clone(),
        geometry: GeometryClass::DecodeEnvelope,
        extents: BindExtents {
            row_count: BEAMS,
            token_count: BEAMS,
            sampled_rows: BEAMS,
            query_len: 1,
            key_len: PROMPT + PARENTS.len() as u32,
        },
        ..InstanceBinding::default()
    };
    let binding = slots.binding(engine, binding, &channels);
    engine::Programs::bind(engine, &binding)
        .expect("the program binds")
        .id
}

/// A lane of `tokens` behind the `held` rows `pages` keep.
fn lane(
    case: &Case,
    opened: &Opened<backend::Engine>,
    held: u32,
    tokens: Vec<u32>,
    pages: &[u32],
) -> Lane {
    let rows = tokens.len() as u32;
    let (list, ..) = opened.sets[0].lists[0];
    Lane {
        word: case.word(&opened.trace, 0, rows, false),
        kv: KvDelta {
            held,
            folded: held.min(PROMPT),
            write_end: held + rows,
            ..KvDelta::default()
        },
        readout: Readout::Last,
        rs_reset: if held == 0 {
            RsReset::Fresh
        } else {
            RsReset::Held
        },
        tables: vec![(
            list,
            pages[..(held + rows).div_ceil(PAGE) as usize].to_vec(),
        )],
        tokens,
        ..Lane::default()
    }
}

/// Fires `lanes`, of `instance`'s program where one is given: what each read
/// out for the host.
fn fire(
    engine: &mut backend::Engine,
    lanes: Vec<Lane>,
    instance: Option<InstanceId>,
) -> Vec<Vec<f32>> {
    let attachment = |instance| Attachment {
        lane: 0,
        lanes: lanes.len() as u32,
        instance,
        adapter_only: false,
        scratch: ScratchPlace::None,
    };
    let step = Step {
        attachments: instance.map(attachment).into_iter().collect(),
        lanes,
        ..Step::default()
    };
    let mut ticket = engine
        .submit(&FrameSubmission::of(engine::fire::TOP_RUNG, step))
        .expect("the fire is taken");
    assert!(ticket.refused.is_empty(), "{:?}", ticket.refused);
    engine.settle_frame(&mut ticket).expect("the fire settles");
    (ticket.steps[0].readouts.iter())
        .map(|readout| readout.values.clone())
        .collect()
}

/// The largest difference of any beam from its own history, over the largest
/// value read out, where the beams are told `parents` of the fire `at`.
fn off(told: impl Fn(usize) -> [u32; BEAMS as usize]) -> f32 {
    let case = (CASES.iter())
        .find(|case| case.name == "kv_append, plan, paged")
        .expect("a case");
    let mut opened = open::<Suite>(case, Laid::Apart, 0).expect("the case loads");
    let instance = bind(&mut opened);
    let pages = |opened: &Opened<backend::Engine>, sets: std::ops::Range<usize>| -> Vec<u32> {
        (opened.sets[sets].iter())
            .flat_map(|set| set.lists[0].2.clone())
            .collect()
    };
    // (the beams' pages, a column each fire past the first, and those pending)
    let reserve = pages(&opened, 0..4);
    let own = pages(&opened, 4..5);
    let token = |at: u32, seed: u32| mixed(at, seed) % VOCAB;
    let prompt: Vec<u32> = (0..PROMPT).map(|at| token(at, 3)).collect();
    let first = lane(case, &opened, 0, prompt.clone(), &reserve);
    fire(&mut opened.engine, vec![first], None);
    let mut histories = vec![prompt; BEAMS as usize];
    for (at, parents) in PARENTS.iter().enumerate() {
        let held = PROMPT + at as u32;
        let tokens: Vec<u32> = (0..BEAMS).map(|beam| token(held, 100 + beam)).collect();
        histories = (parents.iter().zip(&tokens))
            .map(|(&parent, &token)| [&histories[parent as usize][..], &[token]].concat())
            .collect();
        for (channel, cell) in [(0, &tokens[..]), (1, &told(at)[..])] {
            let bytes: Vec<u8> = cell.iter().flat_map(|word| word.to_le_bytes()).collect();
            let put = engine::Channels::publish(&mut opened.engine, instance, channel, &bytes);
            assert!(put.expect("the cell publishes"), "the ring had room");
        }
        // (what the runtime reserves before a fire: a page a beam for each
        // column and the one it opens, those handed out and those let go by
        // the frame in flight, and the prompt's own)
        let column = held / PAGE - PROMPT / PAGE;
        let named = PROMPT / PAGE + BEAMS * (column + 2) + BEAMS + 1;
        let reserve = &reserve[..named as usize];
        // (a set's lanes ride a seat each)
        let lanes = (0..)
            .zip(&tokens)
            .map(|(slot, &token)| Lane {
                slot,
                reserve: reserve.to_vec(),
                ..lane(case, &opened, held, vec![token], reserve)
            })
            .collect();
        fire(&mut opened.engine, lanes, Some(instance));
    }
    // One row more reads every row a beam's list holds, as the same history
    // fired whole does.
    let held = PROMPT + PARENTS.len() as u32;
    let frozen = (PROMPT / PAGE) as usize;
    let (mut most, mut off) = (0f32, 0f32);
    for (beam, history) in (0..BEAMS).zip(&histories) {
        let list = engine::Programs::beam_list(&mut opened.engine, instance, beam);
        let list = list.expect("the beam's list");
        let mut held_in = reserve[..frozen].to_vec();
        // (the columns past the last fire's hold nothing said)
        let columns = (held + 1).div_ceil(PAGE) as usize - frozen;
        held_in.extend((list[..columns].iter()).map(|&page| reserve[frozen + page as usize]));
        let probe = lane(case, &opened, held, vec![token(held, 9)], &held_in);
        let whole = [&history[..], &[token(held, 9)]].concat();
        let whole = lane(case, &opened, 0, whole, &own);
        let got = fire(&mut opened.engine, vec![probe], None);
        let want = fire(&mut opened.engine, vec![whole], None);
        assert_eq!(got[0].len(), want[0].len());
        for (got, want) in got[0].iter().zip(&want[0]) {
            assert!(want.is_finite());
            most = most.max(want.abs());
            off = off.max((got - want).abs());
        }
    }
    off / most
}

#[test]
fn a_beam_answers_as_its_history_fired_whole() {
    if crate::gpu::bound(&crate::gpu::device_boot()).is_none() {
        eprintln!("not asked: no device");
        return;
    }
    let right = off(|at| PARENTS[at]);
    assert!(right <= BAR, "a beam stands {right} from its history");
    let wrong = off(|at| match at {
        7 => [PARENTS[at][1], PARENTS[at][0], PARENTS[at][2]],
        _ => PARENTS[at],
    });
    assert!(wrong > BAR, "other parents go unseen: {wrong}");
}
