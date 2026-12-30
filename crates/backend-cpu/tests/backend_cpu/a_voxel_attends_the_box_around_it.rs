//! `attn.voxel_window` on the host: a voxel attends the box centred on it,
//! moved inward at its clip's edge and no wider than its clip, a head at a
//! time and never a voxel of another clip. Two clips of one fire, one of them
//! narrower than the box, behind a clip of another class that does not run
//! the op, answer the formula at f64; and the first of the two answers
//! what torch does under the window rule of diffusers' LTX-2 diffusion
//! decoder (0.43.0, `_neighborhood_block_mask`).

use backend_cpu::Forward;
use backend_cpu::forward::{StreamLane, StreamStep, Values};
use poem::ops::{attn, gather};
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, fact};
use poem_ir::{InputAxis, Request};

const D: usize = 2;
const C: usize = 2 * D;
const SCALE: f32 = 0.7;
const WINDOW: [u32; 3] = [3, 5, 3];
/// Another class's, before them.
const BEFORE: [u32; 3] = [3, 2, 4];
const CLIPS: [[u32; 3]; 2] = [[4, 5, 6], [2, 7, 1]];
/// Torch's rows of the first clip.
const TORCH: [(usize, [f64; C]); 3] = [
    (0, [-0.303_409, -0.341_778, 0.200_341, 0.456_45]),
    (37, [0.011_351, -0.495_658, -0.154_572, 0.411_573]),
    (119, [0.06, 0.488_353, 0.065_805, -0.452_358]),
];

struct Box3;

impl ForwardHybrid for Box3 {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        (inputs.recorder()).declare_switch("reading", &["pass", "attend"]);
        let pass = inputs.on(fact::switch_is("reading", "pass"));
        let x = pass.input("x", Dtype::F32, InputAxis::Voxel, 3 * C as u32, None);
        poem::output("passed", &x, Some(&pass.grid()));

        let attend = inputs.on(fact::switch_is("reading", "attend"));
        let g = attend.grid();
        let x = attend.input("x", Dtype::F32, InputAxis::Voxel, 3 * C as u32, None);
        let (q, k, v) = gather::split_qkv(&x, C as u32, C as u32);
        let o = attn::voxel_window(&q, &k, &v, &g, WINDOW, D as u32, SCALE);
        poem::output("y", &o.expect("it is recorded"), Some(&g));
    }
}

/// The cells of `n` that cell `at` reads through a side of `window`.
fn reads(at: usize, window: u32, n: u32) -> std::ops::Range<usize> {
    let held = window.min(n) as i64;
    let from = (at as i64 - i64::from(window / 2)).clamp(0, i64::from(n) - held) as usize;
    from..from + held as usize
}

#[test]
fn a_voxel_attends_the_box_around_it() {
    let count = |clip: [u32; 3]| clip.iter().product::<u32>() as usize;
    let rows = CLIPS.map(count);
    let x: Vec<f32> = (0..rows.iter().sum::<usize>() * 3 * C)
        .map(|i| ((5.0 + i as f64 * 1.37).sin() * 1.1) as f32)
        .collect();
    let trace = poem::trace_hybrid("box", &Box3, Platform::Cuda);
    let word = |rows: usize, reading| {
        let asked = Request::new(rows as u32, false).switched("reading", reading);
        trace.facts.word(&asked)
    };
    let lane = |clip: [u32; 3], reading| StreamLane {
        word: word(count(clip), reading),
        rows: count(clip),
        clip: Some(clip),
    };
    let lanes = vec![
        lane(BEFORE, "pass"),
        lane(CLIPS[0], "attend"),
        lane(CLIPS[1], "attend"),
    ];
    let fired = [vec![9.0; count(BEFORE) * 3 * C], x.clone()].concat();
    let outs = Forward::new(trace, None, &|_: &str, _: usize| Vec::new())
        .expect("no weight to load")
        .stream(&StreamStep {
            lanes,
            inputs: vec![("x", fired)],
            tokens: Vec::new(),
        })
        .expect("the step runs");
    let Values::F32(got) = &outs.iter().find(|o| o.name == "y").expect("a `y`").values else {
        panic!("`y` lands floats");
    };
    assert_eq!(got.len(), rows.iter().sum::<usize>() * C);

    let part = |row: usize, part: usize, c: usize| f64::from(x[(row * 3 + part) * C + c]);
    let mut off = 0;
    for ([t, h, w], rows) in CLIPS.into_iter().zip(rows) {
        for r in 0..rows {
            let (plane, width) = ((h * w) as usize, w as usize);
            let at = [r / plane, r % plane / width, r % width];
            let [ts, hs, ws] =
                std::array::from_fn(|axis| reads(at[axis], WINDOW[axis], [t, h, w][axis]));
            let keys: Vec<usize> = (ts.flat_map(|t| hs.clone().map(move |h| (t, h))))
                .flat_map(|(t, h)| ws.clone().map(move |w| off + t * plane + h * width + w))
                .collect();
            for c in 0..C {
                let head = c / D * D..(c / D + 1) * D;
                let weigh = |j: usize| -> f64 {
                    let score: f64 = (head.clone())
                        .map(|c| part(off + r, 0, c) * part(j, 1, c))
                        .sum();
                    (score * f64::from(SCALE)).exp()
                };
                let sum: f64 = keys.iter().map(|&j| weigh(j)).sum();
                let want = keys.iter().map(|&j| weigh(j) * part(j, 2, c)).sum::<f64>() / sum;
                let got = f64::from(got[(off + r) * C + c]);
                assert!(
                    (got - want).abs() < 2e-6,
                    "[{t}, {h}, {w}] row {r} channel {c}: {got}, not {want}"
                );
            }
        }
        off += rows;
    }
    for (row, want) in TORCH {
        for (c, want) in want.into_iter().enumerate() {
            let got = f64::from(got[row * C + c]);
            assert!(
                (got - want).abs() < 2e-6,
                "row {row} channel {c}: {got}, torch {want}"
            );
        }
    }
}
