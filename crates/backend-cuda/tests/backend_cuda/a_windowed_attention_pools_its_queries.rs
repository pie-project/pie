#![cfg(feature = "device")]
//! Hiera's windowed attention over voxel rows, on the card: a frame tiled
//! into windows (`conv.windows`), padded with zero rows at its bottom and
//! right to whole windows, its queries max-pooled 2 x 2 (`conv.max_down`)
//! and tiled again at half the window, each pooled window attending its
//! whole window's rows (the padding's too), then put back on the pooled
//! grid (`conv.unwindows`), its padding cropped. Two clips of different
//! boxes, one padded and one not, answer the direct computation, pooled
//! and not.

use std::path::PathBuf;

use crate::common::bf16_bits;
use backend_cuda::serve::{Clips, Seated};
use backend_cuda::{Boot, EveryRung, Graphs, Knobs, Lane, Recording, Shell};
use poem::ops::{attn, conv};
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, trace_hybrid};
use poem_compiler::{Budget, VoxelLadder};
use poem_ir::{InputAxis, RaggedMask};

const C: usize = 64;
const WINDOW: usize = 4;
/// `[1, 6, 6]` pads to `[1, 8, 8]` at a 4 x 4 window, 16/9 of its rows;
/// `[1, 4, 8]` to itself. Pooled, `[1, 3, 3]` pads to `[1, 4, 4]` at 2 x 2.
const BOXES: [[usize; 3]; 2] = [[1, 6, 6], [1, 4, 8]];
const SHARE: [u32; 2] = [16, 9];

struct Windowed {
    pool: bool,
}

impl ForwardHybrid for Windowed {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let g = inputs.grid();
        let x = inputs.input("voxels", Dtype::Bf16, InputAxis::Voxel, C as u32, None);
        let w = WINDOW as u32;
        let scale = 1.0 / (C as f32).sqrt();
        let (xw, kv) = conv::windows(&x, &g, [w, w], SHARE);
        if !self.pool {
            let o = attn::dense(&xw, &xw, &xw, &kv, C as u32, scale);
            poem::output("y", &conv::unwindows(&o, &g, [w, w], SHARE), Some(&g));
            return;
        }
        let (q, pg) = conv::max_down(&conv::unwindows(&xw, &g, [w, w], SHARE), &g, [1, 2, 2]);
        let (qw, qp) = conv::windows(&q, &pg, [w / 2, w / 2], SHARE);
        let o = attn::ragged(&qw, &xw, &xw, &qp, &kv, C as u32, scale, RaggedMask::None);
        poem::output(
            "y",
            &conv::unwindows(&o, &pg, [w / 2, w / 2], SHARE),
            Some(&pg),
        );
    }
}

fn bf16(x: f32) -> f32 {
    f32::from_bits(u32::from(bf16_bits(x)) << 16)
}

fn drawn(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            bf16(((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0)
        })
        .collect()
}

/// The direct computation: each output voxel (pooled or not) attends the
/// `WINDOW x WINDOW` rows of its window, zero past the clip.
fn reference(x: &[f32], [_, h, w]: [usize; 3], pool: bool) -> Vec<f32> {
    let zero = [0.0f32; C];
    let at = |y: usize, x_: usize| -> &[f32] {
        if y < h && x_ < w {
            &x[(y * w + x_) * C..(y * w + x_ + 1) * C]
        } else {
            &zero
        }
    };
    let f = if pool { 2 } else { 1 };
    let (oh, ow) = (h / f, w / f);
    let mut out = Vec::with_capacity(oh * ow * C);
    for oy in 0..oh {
        for ox in 0..ow {
            let q: Vec<f32> = (0..C)
                .map(|c| {
                    (0..f * f)
                        .map(|k| at(oy * f + k / f, ox * f + k % f)[c])
                        .fold(f32::NEG_INFINITY, f32::max)
                })
                .collect();
            let (wy, wx) = (oy * f / WINDOW * WINDOW, ox * f / WINDOW * WINDOW);
            let keys: Vec<&[f32]> = (0..WINDOW * WINDOW)
                .map(|k| at(wy + k / WINDOW, wx + k % WINDOW))
                .collect();
            let scores: Vec<f64> = keys
                .iter()
                .map(|k| {
                    q.iter().zip(*k).map(|(a, b)| f64::from(a * b)).sum::<f64>() / (C as f64).sqrt()
                })
                .collect();
            let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let e: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
            let sum: f64 = e.iter().sum();
            for c in 0..C {
                let v: f64 = keys.iter().zip(&e).map(|(k, e)| f64::from(k[c]) * e).sum();
                out.push((v / sum) as f32);
            }
        }
    }
    out
}

fn scratch() -> PathBuf {
    let dir = std::env::temp_dir().join(format!("pie-windowed-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    dir
}

#[test]
fn a_windowed_attention_pools_its_queries() {
    if !backend_cuda::device::present() {
        eprintln!("skipping the windowed attention gate: no CUDA device");
        return;
    }
    let dir = scratch();
    let container = dir.join("none.zt");
    let mut writer = ztensor::Writer::create(&container).expect("the container opens");
    writer
        .add("__none__", vec![1], ztensor::Leaf::BF16, &[0u8; 2])
        .expect("a placeholder");
    writer.finish().expect("the container closes");
    let clips: Vec<Vec<f32>> = (BOXES.iter().enumerate())
        .map(|(i, b)| drawn(i as u64 + 7, b[1] * b[2] * C))
        .collect();
    let payloads: Vec<Vec<u8>> = clips
        .iter()
        .map(|v| v.iter().flat_map(|&x| bf16_bits(x).to_le_bytes()).collect())
        .collect();

    for pool in [false, true] {
        let trace = trace_hybrid("windowed", &Windowed { pool }, Platform::Cuda);
        let source = ztensor::Source::open(&container).expect("the container opens");
        let contract = poem::import::Builder::new(&source, 1, Platform::Cuda).build();
        drop(source);
        let max_voxels: u32 = 4 * 16 * 16;
        let mut shell = Shell::load(Boot {
            voxels: Some(VoxelLadder::new(max_voxels, 4)),
            knobs: Knobs {
                pin: Some((Graphs::Off, Some(Recording::Off))),
                // With no weights to weigh, the load's own fire top is one
                // row: too few for two lanes.
                every_rung: Some(EveryRung::To(16)),
                ..Knobs::default()
            },
            ..crate::common::boot(trace, &contract, &container, Budget::new(4, 16), 64, 4)
        })
        .expect("the windowed attention loads");
        shell.open(0).expect("slot 0 opens");
        shell.open(1).expect("slot 1 opens");
        let tokens = [0u32];
        let lanes = [0, 1].map(|slot| {
            Seated::of(Lane {
                slot,
                word: 0,
                tokens: &tokens,
            })
        });
        let boxes = BOXES.map(|b| [b[0] as u32, b[1] as u32, b[2] as u32]);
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
        let answered = shell.fire_voxels(&lanes, &fired).expect("the step fires");
        assert_eq!(answered.len(), 2, "one answer a lane");
        for (lane, (got, _)) in answered.iter().enumerate() {
            let want = reference(&clips[lane], BOXES[lane], pool);
            assert_eq!(
                got.len(),
                want.len(),
                "pool {pool}, lane {lane}: its rows, cropped"
            );
            let worst = got
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            eprintln!("pool {pool}, lane {lane}: max |delta| {worst:.3e}");
            assert!(
                worst < 2e-2,
                "pool {pool}, lane {lane}: max |delta| {worst}"
            );
        }
        drop(shell);
    }
    let _ = std::fs::remove_dir_all(&dir);
}
