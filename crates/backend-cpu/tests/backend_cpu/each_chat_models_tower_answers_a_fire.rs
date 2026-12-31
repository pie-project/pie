//! Each chat model's picture and sound towers run whole on the host, over
//! weights drawn here, at the size of the tests' own miniature. What a
//! picture shows moves the rows from it on and none of the text before it;
//! what a clip holds moves the rows of its encoder that hear it, and where
//! the encoder reads only back, none before.

use backend_cpu::Forward;
use backend_cpu::forward::{Fire, StreamLane, StreamStep, Values};
use engine::fire::StepMedia;
use poem::Platform;
use poem::star::Knobs;
use poem_ir::{Def, Dim, Request, RuntimeInput, Trace, Ty};

fn traced(deployment: &str) -> Trace {
    let stem = deployment.split('(').next().expect("a family");
    let source = poem_compiler::testing::sized_source(&format!("{stem}.poem"))
        .unwrap_or_else(|| panic!("the tests hold a miniature of `{stem}`"));
    poem_compiler::catalog::open_spelled(&source, deployment)
        .unwrap_or_else(|why| panic!("{}", why.0))
        .trace(stem, Platform::Cuda, &Knobs::default())
        .unwrap_or_else(|why| panic!("{deployment}: {why:#}"))
}

/// Weights drawn by their names, small; what a value is held between, wide.
fn plane(name: &str, count: usize) -> Vec<f32> {
    match name {
        _ if name.ends_with("_lo") => return vec![-8.0; count],
        _ if name.ends_with("_hi") => return vec![8.0; count],
        _ => {}
    }
    let mut seed = (name.bytes()).fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
    });
    let mut draw = || {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        ((seed >> 33) as f32 / (1u64 << 31) as f32 - 0.5) * 0.5
    };
    (0..count).map(|_| draw()).collect()
}

/// The rows output `name` reads out of a fire, each of its width.
fn read(
    forward: &mut Forward,
    name: &str,
    step: &StreamStep<'_>,
    fire: &Fire<'_>,
) -> Vec<Vec<f32>> {
    forward.reset_state();
    let outs = (forward.stream_fire(step, fire)).unwrap_or_else(|why| panic!("{name}: {why}"));
    let out = (outs.iter().find(|out| out.name == name)).unwrap_or_else(|| panic!("no `{name}`"));
    let Values::F32(values) = &out.values else {
        panic!("`{name}` is f32");
    };
    assert!(values.iter().all(|v| v.is_finite()), "`{name}` is finite");
    values
        .chunks_exact(out.width)
        .map(<[f32]>::to_vec)
        .collect()
}

/// The rows of `a` that are not `b`'s.
fn moved(a: &[Vec<f32>], b: &[Vec<f32>]) -> Vec<usize> {
    assert_eq!(a.len(), b.len());
    (0..a.len()).filter(|&row| a[row] != b[row]).collect()
}

/// Tokens before the picture, and a picture of 2 x 3 tokens of `side` x
/// `side` patches each, then two more: the logits of each row.
fn seen(trace: &Trace, forward: &mut Forward, side: usize, lit: u8) -> Vec<Vec<f32>> {
    const BEFORE: usize = 3;
    let [high, wide] = [2, 3];
    let shown = high * wide;
    let rows = BEFORE + shown + 2;
    let pixels = (trace.values.iter())
        .find_map(|value| match (&value.def, &value.ty) {
            (Def::Input(RuntimeInput::Patches), Ty::Tensor { shape, .. }) => match shape[..] {
                [_, Dim::Const(width)] => Some(width as usize),
                _ => None,
            },
            _ => None,
        })
        .expect("the program reads patches");
    let patches = shown * side * side;
    let positions = (0..high)
        .flat_map(|row| (0..wide).map(move |col| (row, col)))
        .flat_map(|(row, col)| {
            (0..side * side).flat_map(move |at| [0, row * side + at / side, col * side + at % side])
        })
        .map(|at| at as i32)
        .collect();
    let mut bytes: Vec<u8> = (0..patches * pixels).map(|i| (i * i % 251) as u8).collect();
    bytes[0] = lit;
    let last = (BEFORE + shown - 1) as i32;
    let media = StepMedia {
        lane: 0,
        rows: vec![patches as u32],
        patches: bytes,
        routes: (BEFORE as i32..=last)
            .chain(std::iter::repeat(-1))
            .take(patches)
            .collect(),
        positions,
        grids: vec![1, (high * side) as i32, (wide * side) as i32],
        token_positions: (0..rows as i32).flat_map(|row| [row; 3]).collect(),
        marks: vec![],
        ends: (BEFORE as i32..=last).map(|row| [row, last]).collect(),
        runs: vec![0],
        places: vec![],
    };
    let asked = Request::new(rows as u32, false).with_media(true);
    let step = StreamStep {
        lanes: vec![StreamLane {
            word: trace.facts.word(&asked),
            rows,
            clip: None,
        }],
        inputs: vec![],
        tokens: (0..rows as u32).map(|i| 7 * i % 90).collect(),
    };
    let positions: Vec<i32> = (0..rows as i32).collect();
    let fire = Fire {
        positions: Some(&positions),
        media: &[media],
        ..Fire::default()
    };
    read(forward, "logits", &step, &fire)
}

#[test]
fn each_chat_models_picture_tower_answers_a_fire() {
    for (deployment, side) in [
        ("gemma4(size=mini)", 3),
        ("gemma4_diffusion(size=mini)", 3),
        ("inkling(size=mini)", 4),
        ("minimax_m3(size=mini)", 2),
        ("kimi_k3(size=mini)", 2),
        ("dots3_note(size=mini)", 2),
    ] {
        let trace = traced(deployment);
        let mut forward = (Forward::new(trace.clone(), None, &plane))
            .unwrap_or_else(|why| panic!("{deployment}: {why}"));
        let dark = seen(&trace, &mut forward, side, 0);
        let lit = seen(&trace, &mut forward, side, 255);
        let moved = moved(&dark, &lit);
        assert_eq!(
            moved.first(),
            Some(&3),
            "{deployment}: the picture's first pixel moves its rows, not the text's before it: {moved:?}"
        );
    }
}

/// The rows `reading` makes of `inputs`, a clip of `extent` or rows alone.
fn heard(
    trace: &Trace,
    forward: &mut Forward,
    reading: &str,
    (rows, extent): (usize, Option<[u32; 3]>),
    (input, values): (&'static str, Vec<f32>),
) -> Vec<Vec<f32>> {
    let asked = Request::new(rows as u32, false).switched("reading", reading);
    let step = StreamStep {
        lanes: vec![StreamLane {
            word: trace.facts.word(&asked),
            rows,
            clip: extent,
        }],
        inputs: vec![(input, values)],
        tokens: Vec::new(),
    };
    let output = if reading == "audio.conv" {
        "features"
    } else {
        "hidden"
    };
    read(forward, output, &step, &Fire::default())
}

/// A log-mel of `bands` by `frames`, `loud` at the first band of frame `at`.
fn mel(bands: usize, frames: usize, at: usize, loud: f32) -> Vec<f32> {
    let mut mel: Vec<f32> = (0..bands * frames)
        .map(|i| (i * i % 97) as f32 / 48.0 - 1.0)
        .collect();
    mel[at] = loud;
    mel
}

#[test]
fn each_chat_models_sound_tower_answers_a_fire() {
    const FRAMES: usize = 80;
    // Its bands, and the first row frame 40 moves.
    for (deployment, bands, first) in [
        ("gemma4(size=mini)", 16, 10),
        ("inkling(size=mini)", 80, 40),
    ] {
        let trace = traced(deployment);
        let mut forward = (Forward::new(trace.clone(), None, &plane))
            .unwrap_or_else(|why| panic!("{deployment}: {why}"));
        let clip = (bands * FRAMES, Some([1, bands as u32, FRAMES as u32]));
        let mut of = |loud| {
            let mel = mel(bands, FRAMES, 40, loud);
            heard(&trace, &mut forward, "audio.encode", clip, ("mel", mel))
        };
        let moved = moved(&of(-1.5), &of(1.5));
        assert_eq!(moved.first(), Some(&first), "{deployment}: {moved:?}");
    }

    // One of two readings, its encoder's rows each reading them all.
    let trace = traced("dots3_note(size=mini)");
    let mut forward = Forward::new(trace.clone(), None, &plane).expect("the miniature loads");
    let clip = (16 * FRAMES, Some([1, 16, FRAMES as u32]));
    let mut of = |loud| {
        let mel = mel(16, FRAMES, 40, loud);
        let rows = heard(&trace, &mut forward, "audio.conv", clip, ("mel", mel));
        assert_eq!(rows.len(), FRAMES / 8);
        let stem = (rows.len(), None);
        heard(
            &trace,
            &mut forward,
            "audio.encode",
            stem,
            ("rows", rows.concat()),
        )
    };
    let moved = moved(&of(-1.5), &of(1.5));
    assert_eq!(moved.len(), FRAMES / 8, "{moved:?}");
}
