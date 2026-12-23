#![cfg(feature = "device")]
//! A ragged attention of heads 40 wide, run padded to the tensor-core
//! kernel's 64 with its output landing over the padded queries: each of a
//! frame's windows attending its own rows, every head at its own width and
//! scale, against the direct computation.

use crate::common::{bf16, bf16_bits};
use backend_cuda::serve::{Clips, Seated};
use backend_cuda::{Boot, Graphs, Knobs, Lane, Recording, Shell};
use poem::ops::{attn, conv};
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, trace_hybrid};
use poem_compiler::{Budget, VoxelLadder};
use poem_ir::{InputAxis, RaggedMask};

const HEAD: usize = 40;
const HEADS: usize = 3;
const C: usize = HEAD * HEADS;
const WINDOW: usize = 4;
const BOX: [usize; 3] = [1, 8, 8];
const SHARE: [u32; 2] = [1, 1];

struct Narrow;

impl ForwardHybrid for Narrow {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let g = inputs.grid();
        let x = inputs.input("voxels", Dtype::Bf16, InputAxis::Voxel, C as u32, None);
        let w = WINDOW as u32;
        let (xw, kv) = conv::windows(&x, &g, [w, w], SHARE);
        let scale = 1.0 / (HEAD as f32).sqrt();
        let o = attn::ragged(
            &xw,
            &xw,
            &xw,
            &kv,
            &kv,
            HEAD as u32,
            scale,
            RaggedMask::None,
        )
        .unwrap();
        poem::output("y", &conv::unwindows(&o, &g, [w, w], SHARE), Some(&g));
    }
}

/// Each voxel's every head attending the same head of its window's rows.
fn reference(x: &[f32]) -> Vec<f32> {
    let [_, h, w] = BOX;
    let mut out = vec![0f32; x.len()];
    for y in 0..h {
        for x_ in 0..w {
            let (wy, wx) = (y / WINDOW * WINDOW, x_ / WINDOW * WINDOW);
            let keys: Vec<usize> = (0..WINDOW * WINDOW)
                .map(|k| (wy + k / WINDOW) * w + wx + k % WINDOW)
                .collect();
            let row = y * w + x_;
            for head in 0..HEADS {
                let at = |r: usize| &x[r * C + head * HEAD..r * C + (head + 1) * HEAD];
                let scores: Vec<f64> = (keys.iter())
                    .map(|&k| {
                        let dot: f64 = (at(row).iter().zip(at(k)))
                            .map(|(a, b)| f64::from(a * b))
                            .sum();
                        dot / (HEAD as f64).sqrt()
                    })
                    .collect();
                let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let e: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
                let sum: f64 = e.iter().sum();
                for c in 0..HEAD {
                    let v: f64 = keys
                        .iter()
                        .zip(&e)
                        .map(|(&k, e)| f64::from(at(k)[c]) * e)
                        .sum();
                    out[row * C + head * HEAD + c] = (v / sum) as f32;
                }
            }
        }
    }
    out
}

#[test]
fn a_narrow_head_attends_at_its_own_width() {
    if !crate::common::require_device() {
        return;
    }
    let dir = tempfile::tempdir().expect("a scratch directory");
    let container = dir.path().join("none.zt");
    let mut writer = ztensor::Writer::create(&container).expect("the container opens");
    writer
        .add("__none__", vec![1], ztensor::Leaf::BF16, &[0u8; 2])
        .expect("a placeholder");
    writer.finish().expect("the container closes");
    let mut s = 11u64;
    let x: Vec<f32> = (0..BOX.iter().product::<usize>() * C)
        .map(|_| {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            bf16(((s >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 2.0)
        })
        .collect();
    let payload: Vec<u8> = x.iter().flat_map(|&v| bf16_bits(v).to_le_bytes()).collect();

    let trace = trace_hybrid("narrow", &Narrow, Platform::Cuda);
    let source = ztensor::Source::open(&container).expect("the container opens");
    let contract = poem::import::Builder::new(&source, 1, Platform::Cuda)
        .build()
        .expect("the contract builds");
    drop(source);
    let mut shell = Shell::load(Boot {
        voxels: Some(VoxelLadder::new(4 * 16 * 16, 4)),
        knobs: Knobs {
            pin: Some((Graphs::Off, Some(Recording::Off))),
            ..Knobs::default()
        },
        ..crate::common::boot(trace, &contract, &container, Budget::new(4, 16), 64, 4)
    })
    .expect("the attention loads");
    shell.open(0).expect("slot 0 opens");
    let tokens = [0u32];
    let lanes = [Seated::of(Lane {
        slot: 0,
        word: 0,
        tokens: &tokens,
    })];
    let boxes = [BOX.map(|n| n as u32)];
    let fired = [Clips {
        lane: 0,
        clips: &boxes,
        payload: &payload,
        input: 0,
    }];
    let answered = shell.fire_voxels(&lanes, &fired).expect("the step fires");
    let (got, _) = &answered[0];
    let want = reference(&x);
    assert_eq!(got.len(), want.len());
    let worst = (got.iter().zip(&want))
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    assert!(worst < 2e-2, "max |delta| {worst}");
}
