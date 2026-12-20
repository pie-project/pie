//! `conv.max_down` on the host: each channel's largest value over each
//! 2 x 2 block of a clip's frames, two clips of different boxes, the time
//! axis pooled too (`[2, 2, 2]`), a clip of odd frames padded at its front.

use backend_cpu::Forward;
use backend_cpu::forward::{StreamLane, StreamStep, Values};
use poem::ops::conv;
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows};
use poem_ir::InputAxis;

const C: usize = 3;
const BOXES: [[usize; 3]; 2] = [[2, 4, 6], [3, 2, 2]];

struct Pool;

impl ForwardHybrid for Pool {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let g = inputs.grid();
        let x = inputs.input("voxels", Dtype::Bf16, InputAxis::Voxel, C as u32, None);
        let (y, yg) = conv::max_down(&x, &g, [2, 2, 2]);
        poem::output("y", &y, Some(&yg));
    }
}

/// Each output voxel's channels: the largest over its block, a frame
/// before the clip's first holding nothing.
fn reference(x: &[f32], [t, h, w]: [usize; 3]) -> Vec<f32> {
    let front = t.div_ceil(2) * 2 - t;
    let mut out = Vec::new();
    for ot in 0..t.div_ceil(2) {
        for oy in 0..h / 2 {
            for ox in 0..w / 2 {
                for c in 0..C {
                    let mut m = f32::NEG_INFINITY;
                    for k in 0..8 {
                        let Some(ft) = (ot * 2 + k / 4).checked_sub(front) else {
                            continue;
                        };
                        let (fy, fx) = (oy * 2 + k / 2 % 2, ox * 2 + k % 2);
                        m = m.max(x[((ft * h + fy) * w + fx) * C + c]);
                    }
                    out.push(m);
                }
            }
        }
    }
    out
}

#[test]
fn a_max_pool_keeps_each_blocks_largest() {
    let trace = poem::trace_hybrid("max-pool", &Pool, Platform::Cuda);
    let mut forward =
        Forward::new(trace, None, &|_: &str, _: usize| Vec::new()).expect("no weights to load");
    // (distinct values a clip, exact in bf16)
    let clips: Vec<Vec<f32>> = (BOXES.iter().enumerate())
        .map(|(i, b)| {
            let n = b.iter().product::<usize>() * C;
            (0..n)
                .map(|k| ((k * 37 + i * 11) % 101) as f32 - 50.0)
                .collect()
        })
        .collect();
    let step = StreamStep {
        lanes: BOXES
            .iter()
            .map(|b| StreamLane {
                word: 0,
                rows: b.iter().product(),
                clip: Some(b.map(|n| n as u32)),
            })
            .collect(),
        inputs: vec![("voxels", clips.concat())],
        tokens: Vec::new(),
    };
    let outs = forward.stream(&step).expect("the step runs");
    let y = outs
        .iter()
        .find(|o| o.name == "y")
        .expect("the step reads out y");
    let Values::F32(got) = &y.values else {
        panic!("a float output")
    };
    let want: Vec<f32> = (clips.iter().zip(BOXES))
        .flat_map(|(x, b)| reference(x, b))
        .collect();
    assert_eq!(got, &want);
}
