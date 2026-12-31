//! A picture's rows answer the same read alone, beside another lane's picture and a lane of text
//! in either order, and cut across fires, each of which carries the whole tower and drops the rows
//! that land outside it. Qwen3-VL's miniature runs on the host over weights drawn here: its patches
//! turn by row and column, merge four to a token, land on their token rows and are read again by a
//! layer of the text, whose rows turn by three axes.

use std::sync::Arc;

use backend_cpu::forward::{Fire, StreamLane, StreamStep, Values};
use backend_cpu::{CpuBackend, Forward};
use engine::fire::{FrameId, KvDelta, Lane, Readout, Step, StepMedia};
use engine::wire::{
    Backend, ControlPlan, FramePacket, ShardCoord, ShardLoadPlan, StepControl, StepPacket, WaveSlot,
};
use poem::Platform;
use poem::star::Knobs;
use poem_ir::{Request, Trace};

/// A patch's values: both its frames'.
const PIXELS: usize = 2 * 16 * 16 * 3;

/// Where each of a request's rows turns, and its picture.
type Asked = (Vec<[i32; 3]>, Option<StepMedia>);

fn plane(name: &str, count: usize) -> Vec<f32> {
    let mut seed = (name.bytes()).fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
    });
    let mut draw = || {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        ((seed >> 33) as f32 / (1u64 << 31) as f32 - 0.5) * 0.5
    };
    (0..count).map(|_| draw()).collect()
}

/// `before` tokens and, where a `grid` of blocks is given, its picture and two tokens more.
fn request(before: usize, grid: Option<[usize; 2]>) -> Asked {
    let mut turns: Vec<[i32; 3]> = (0..before as i32).map(|p| [p; 3]).collect();
    let Some([rows, cols]) = grid else {
        return (turns, None);
    };
    let (n, start) = (4 * rows * cols, before as i32);
    let mut positions = Vec::new();
    for (row, col) in (0..rows).flat_map(|r| (0..cols).map(move |c| (r as i32, c as i32))) {
        turns.push([start, start + row, start + col]);
        for (down, right) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
            positions.extend([0, 2 * row + down, 2 * col + right]);
        }
    }
    let landed = start..turns.len() as i32;
    let next = start + rows.max(cols) as i32;
    turns.extend([[next; 3], [next + 1; 3]]);
    let media = StepMedia {
        lane: 0,
        rows: vec![n as u32],
        patches: (0..n * PIXELS).map(|i| (i * i % 251) as u8).collect(),
        routes: (landed.chain(std::iter::repeat(-1)).take(n)).collect(),
        positions,
        grids: vec![1, 2 * rows as i32, 2 * cols as i32],
        token_positions: turns.iter().flatten().copied().collect(),
        marks: vec![],
        ends: vec![],
        runs: vec![0],
        places: vec![],
    };
    (turns, Some(media))
}

/// The logits of a fire over `lanes`, each its request's rows `from..to`.
fn fire(forward: &mut Forward, trace: &Trace, lanes: &[(&Asked, usize, usize)]) -> Vec<f32> {
    let mut step = StreamStep {
        lanes: vec![],
        inputs: vec![],
        tokens: vec![],
    };
    let (mut positions, mut media) = (vec![], vec![]);
    for (l, &((_, picture), from, to)) in lanes.iter().enumerate() {
        let asked = Request::new((to - from) as u32, false).with_media(picture.is_some());
        step.lanes.push(StreamLane {
            word: trace.facts.word(&asked),
            rows: to - from,
            clip: None,
        });
        step.tokens.extend((from..to).map(|i| (7 * i % 90) as u32));
        positions.extend(from as i32..to as i32);
        media.extend(picture.clone().map(|mut m| {
            m.lane = l as u32;
            m.token_positions = m.token_positions[3 * from..3 * to].to_vec();
            for route in &mut m.routes {
                let inside = (from as i32..to as i32).contains(route);
                *route = if inside { *route - from as i32 } else { -1 };
            }
            m
        }));
    }
    let seats: Vec<usize> = (0..lanes.len()).collect();
    let outs = forward
        .stream_fire(
            &step,
            &Fire {
                positions: Some(&positions),
                groups: Some(&seats),
                seats: Some(&seats),
                media: &media,
                ..Fire::default()
            },
        )
        .unwrap_or_else(|why| panic!("the fire runs: {why}"));
    match &(outs.iter().find(|o| o.name == "logits"))
        .expect("logits")
        .values
    {
        Values::F32(v) => v.clone(),
        Values::I32(_) => panic!("logits are f32"),
    }
}

fn miniature() -> Trace {
    let source = poem_compiler::testing::sized_source("qwen3_vl.poem").expect("a miniature");
    poem_compiler::catalog::open_spelled(&source, "qwen3_vl(size=mini)")
        .unwrap_or_else(|why| panic!("{}", why.0))
        .trace("qwen3_vl_mini", Platform::Cuda, &Knobs::default())
        .expect("the miniature traces")
}

#[test]
fn a_picture_reads_alike_alone_beside_others_and_across_fires() {
    let trace = miniature();
    let mut forward = (Forward::new(trace.clone(), None, &plane))
        .expect("the forward builds")
        .exact();
    let mut run = |fires: &[&[(&_, usize, usize)]]| -> Vec<f32> {
        forward.reset_state();
        (fires.iter())
            .flat_map(|lanes| fire(&mut forward, &trace, lanes))
            .collect()
    };
    let alike = |a: &[f32], b: &[f32], what: &str| {
        let most = a.iter().fold(0f32, |m, v| m.max(v.abs()));
        let far = (a.iter().zip(b)).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
        assert!(a.len() == b.len() && far <= 1e-5 * most, "{what}: {far}");
    };

    let (wide, tall, text) = (
        request(3, Some([2, 3])),
        request(2, Some([3, 1])),
        request(5, None),
    );
    let [w, t, p] = [&wide, &tall, &text].map(|of| (of, 0, of.0.len()));
    let alone = [w, t, p].map(|lane| run(&[&[lane]]));
    let [a, b, c] = &alone;
    alike(&[&a[..], c, b].concat(), &run(&[&[w, p, t]]), "wide first");
    alike(&[&b[..], c, a].concat(), &run(&[&[t, p, w]]), "tall first");
    let cut = run(&[&[(&wide, 0, 4)], &[(&wide, 4, 7)], &[(&wide, 7, w.2)]]);
    alike(a, &cut, "across fires");

    // (and its pixels are what it answers by)
    let mut dark = wide.clone();
    dark.1.as_mut().expect("a picture").patches.fill(0);
    let far = run(&[&[(&dark, 0, w.2)]]);
    assert!(a.iter().zip(&far).any(|(x, y)| (x - y).abs() > 1e-2));

    // A step carries no picture: its text answers as a fire of it alone.
    forward.reset_state();
    let (tokens, every): (Vec<u32>, Vec<u32>) = (0..5).map(|i| (7 * i % 90, i)).unzip();
    let word = trace.facts.word(&Request::new(5, false));
    let stepped = (forward.step_reading(&tokens, 0, word, &every)).expect("the text steps");
    let logits = stepped.iter().find(|out| out.name == "logits");
    let Values::F32(logits) = &logits.expect("logits").values else {
        panic!("logits are f32");
    };
    alike(c, logits, "a step of text");
}

/// A served answer goes on past a picture: its tokens stand behind their
/// places in the kv, which a picture's rows fill, and read the picture's keys
/// whole, on the slot that read the picture and on one that reads it back
/// from its pages.
#[test]
fn an_answer_goes_on_past_a_picture() {
    const PAGE: u32 = 16;
    let trace = miniature();
    // 24 tokens of a picture that turns as 6 do, then two; then the answer
    let mut asked = request(9, Some([4, 6]));
    let prompt = asked.0.len();
    let [mut next, ..] = asked.0[prompt - 1];
    for _ in 0..3 {
        next += 1;
        asked.0.push([next; 3]);
    }
    if let Some(media) = &mut asked.1 {
        media.token_positions = asked.0.iter().flatten().copied().collect();
    }
    let mut forward = Forward::new(trace.clone(), None, &plane).expect("the forward builds");
    let whole = fire(&mut forward, &trace, &[(&asked, 0, asked.0.len())]);
    let width = whole.len() / asked.0.len();

    let mut backend = CpuBackend::with_weights(Arc::new(plane));
    let request = engine::LoadRequest {
        trace: trace.clone(),
        checkpoint: engine::load::Checkpoint::None,
        budgets: engine::load::Budgets {
            max_lanes: 2,
            max_tokens: 64,
            max_context: 128,
            max_patches: Some(256),
            page_size: PAGE,
            ..Default::default()
        },
        residency: Default::default(),
        ordinal: 0,
        frames_in_flight: 1,
        steps: Default::default(),
        contract: None,
    };
    let plan = ShardLoadPlan {
        handshake: Default::default(),
        coord: ShardCoord::default(),
        request,
        comm: Default::default(),
        global_analysis: None,
    };
    backend.open(plan).expect("the miniature opens");
    // the logits of the last of the request's rows `from..to`, on `slot`
    let mut served = |slot: u32, from: usize, to: usize| -> Vec<f32> {
        let media = asked.1.clone().filter(|_| from == 0).map(|mut media| {
            media.token_positions.truncate(3 * to);
            media
        });
        let word = Request::new((to - from) as u32, false).with_media(media.is_some());
        let step = Step {
            lanes: vec![Lane {
                slot,
                word: trace.facts.word(&word),
                tokens: (from..to).map(|i| (7 * i % 90) as u32).collect(),
                positions: asked.0[from..to]
                    .iter()
                    .map(|turn| turn[0] as u32)
                    .collect(),
                kv: KvDelta {
                    held: from as u32,
                    ..Default::default()
                },
                tables: vec![(engine::ShapeId(0), vec![1, 2, 3])],
                readout: Readout::Last,
                ..Lane::default()
            }],
            media: media.into_iter().collect(),
            ..Step::default()
        };
        let packet = FramePacket {
            frame_id: FrameId(0),
            wave_slot: WaveSlot(0),
            steps: vec![StepPacket {
                control: ControlPlan::Inline(StepControl::from_step(&step, PAGE)),
                step,
                inbound_cells: Vec::new(),
            }],
            cleared: engine::fire::TOP_RUNG,
            barrier: false,
        };
        let ack = backend
            .fire(packet)
            .unwrap_or_else(|why| panic!("rows {from}..{to} on slot {slot}: {why}"));
        ack.steps[0].readouts[0].values.to_vec()
    };
    let mut alike = |slot, from, to: usize| {
        let row = &whole[(to - 1) * width..to * width];
        let far = (served(slot, from, to).iter().zip(row))
            .fold(0f32, |most, (a, b)| most.max((a - b).abs()));
        assert!(far <= 1e-5, "rows {from}..{to} on slot {slot}: {far}");
    };
    alike(0, 0, prompt);
    alike(0, prompt, prompt + 1);
    alike(0, prompt + 1, prompt + 2);
    alike(1, prompt, prompt + 3);
}
