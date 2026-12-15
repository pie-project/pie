#![cfg(feature = "device")]
//! `conv.max_down` on the card: each channel's largest value over each
//! 2 x 2 x 2 block of a clip, two clips of different boxes, a clip of odd
//! frames padded at its front.

use crate::common::bf16_bits;
use backend_cuda::serve::{Clips, Seated};
use backend_cuda::{Boot, EveryRung, Graphs, Knobs, Lane, Recording, Shell};
use poem::ops::conv;
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, trace_hybrid};
use poem_compiler::{Budget, VoxelLadder};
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
    if !backend_cuda::device::present() {
        eprintln!("skipping the max pool gate: no CUDA device");
        return;
    }
    let dir = std::env::temp_dir().join(format!("pie-max-pool-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    let container = dir.join("none.zt");
    let mut writer = ztensor::Writer::create(&container).expect("the container opens");
    writer
        .add("__none__", vec![1], ztensor::Leaf::BF16, &[0u8; 2])
        .expect("a placeholder");
    writer.finish().expect("the container closes");

    let trace = trace_hybrid("max-pool", &Pool, Platform::Cuda);
    let source = ztensor::Source::open(&container).expect("the container opens");
    let contract = poem::import::Builder::new(&source, 1, Platform::Cuda).build();
    drop(source);
    let mut shell = Shell::load(Boot {
        voxels: Some(VoxelLadder::new(256, 4)),
        knobs: Knobs {
            pin: Some((Graphs::Off, Some(Recording::Off))),
            // With no weights to weigh, the load's own fire top is one row:
            // too few for two lanes.
            every_rung: Some(EveryRung::To(16)),
            ..Knobs::default()
        },
        ..crate::common::boot(trace, &contract, &container, Budget::new(4, 16), 64, 4)
    })
    .expect("the max pool loads");
    shell.open(0).expect("slot 0 opens");
    shell.open(1).expect("slot 1 opens");

    // (distinct values a clip, exact in bf16)
    let clips: Vec<Vec<f32>> = (BOXES.iter().enumerate())
        .map(|(i, b)| {
            let n = b.iter().product::<usize>() * C;
            (0..n)
                .map(|k| ((k * 37 + i * 11) % 101) as f32 - 50.0)
                .collect()
        })
        .collect();
    let payloads: Vec<Vec<u8>> = clips
        .iter()
        .map(|v| v.iter().flat_map(|&x| bf16_bits(x).to_le_bytes()).collect())
        .collect();
    let tokens = [0u32];
    let lanes = [0, 1].map(|slot| {
        Seated::of(Lane {
            slot,
            word: 0,
            tokens: &tokens,
        })
    });
    let boxes = BOXES.map(|b| b.map(|n| n as u32));
    let fired = [
        Clips {
            lane: 0,
            clips: &boxes[..1],
            payload: &payloads[0],
        },
        Clips {
            lane: 1,
            clips: &boxes[1..],
            payload: &payloads[1],
        },
    ];
    let answered = shell.fire_voxels(&lanes, &fired).expect("the pool fires");
    assert_eq!(answered.len(), 2, "one answer a lane");
    for (lane, (got, _)) in answered.iter().enumerate() {
        assert_eq!(got, &reference(&clips[lane], BOXES[lane]), "lane {lane}");
    }
    drop(shell);
    let _ = std::fs::remove_dir_all(&dir);
}
