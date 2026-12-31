#![cfg(feature = "device")]
//! `attn.voxel_window` through the engine (`kernels/cuda/attn/voxel_window.cu`):
//! two clips, one narrower than the box, a fire each, answer what
//! backend-cpu's reference answers of the same trace, by the tensor cores
//! over bf16 rows and by the plain kernel over f32 ones.

use std::path::PathBuf;

use crate::common::{bf16, bf16_bits};
use backend_cpu::Forward;
use backend_cpu::forward::{StreamLane, StreamStep, Values};
use backend_cuda::serve::{Clips, Seated};
use backend_cuda::{Boot, Graphs, Knobs, Lane, Recording, Shell};
use poem::ops::{attn, gather};
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, Trace, trace_hybrid};
use poem_compiler::testing;
use poem_compiler::{Budget, VoxelLadder};
use poem_ir::InputAxis;

/// Two heads.
const C: usize = 64;
const BOXES: [[u32; 3]; 2] = [[7, 10, 9], [2, 7, 1]];

/// Over rows of the type.
struct Boxed(Dtype);

impl ForwardHybrid for Boxed {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let grid = inputs.grid();
        let x = inputs.input("qkv", self.0, InputAxis::Voxel, 3 * C as u32, None);
        let (q, k, v) = gather::split_qkv(&x, C as u32, C as u32);
        let o = attn::voxel_window(&q, &k, &v, &grid, [5, 3, 5], C as u32 / 2, 0.2);
        poem::output("o", &o.expect("it is recorded"), Some(&grid));
    }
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

fn rows(b: [u32; 3]) -> usize {
    b.iter().product::<u32>() as usize
}

/// backend-cpu's `o` over the clips: the reference.
fn host(trace: &Trace, clips: &[Vec<f32>]) -> Vec<f32> {
    let mut forward =
        Forward::new(trace.clone(), None, &|_: &str, _: usize| Vec::new()).expect("no weights");
    let outs = forward
        .stream(&StreamStep {
            lanes: BOXES
                .iter()
                .map(|&b| StreamLane {
                    word: 0,
                    rows: rows(b),
                    clip: Some(b),
                })
                .collect(),
            inputs: vec![("qkv", clips.concat())],
            tokens: Vec::new(),
        })
        .expect("the host step runs");
    match &outs.iter().find(|o| o.name == "o").expect("an `o`").values {
        Values::F32(o) => o.clone(),
        _ => panic!("`o` is a float output"),
    }
}

fn scratch() -> PathBuf {
    let dir = std::env::temp_dir().join(format!("pie-voxel-window-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    dir
}

/// How far the engine's rows of `dtype` lie from the reference's, at the most.
fn worst(dtype: Dtype) -> f32 {
    let dir = scratch();
    let container = dir.join("none.zt");
    let mut writer = ztensor::Writer::create(&container).expect("the container opens");
    writer
        .add("__none__", vec![1], ztensor::Leaf::BF16, &[0u8; 2])
        .expect("a placeholder");
    writer.finish().expect("the container closes");
    let clips: Vec<Vec<f32>> = (BOXES.iter().enumerate())
        .map(|(i, &b)| drawn(i as u64 + 7, rows(b) * 3 * C))
        .collect();
    let payloads: Vec<Vec<u8>> = clips
        .iter()
        .map(|clip| match dtype {
            Dtype::F32 => clip.iter().flat_map(|x| x.to_le_bytes()).collect(),
            _ => (clip.iter())
                .flat_map(|&x| bf16_bits(x).to_le_bytes())
                .collect(),
        })
        .collect();

    let trace = trace_hybrid("box", &Boxed(dtype), Platform::Cuda);
    let want = host(&trace, &clips);
    let source = ztensor::Source::open(&container).expect("the container opens");
    let contract = poem::import::Builder::new(&source, 1, Platform::Cuda)
        .build()
        .expect("the contract builds");
    drop(source);
    let mut shell = Shell::load(Boot {
        voxels: Some(VoxelLadder::new(4 * 7 * 10 * 9, 4)),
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
    // A clip a fire: the reference answers both in one step, each clip its
    // own rows alone (backend-cpu's own test pins that).
    let mut got: Vec<f32> = Vec::new();
    for (clip, payload) in BOXES.iter().zip(&payloads) {
        let fired = [Clips {
            lane: 0,
            clips: std::slice::from_ref(clip),
            payload,
            input: 0,
        }];
        let answered = shell.fire_voxels(&lanes, &fired).expect("the step fires");
        got.extend(answered.iter().flat_map(|(o, _)| o.clone()));
    }
    let _ = std::fs::remove_dir_all(&dir);
    testing::worst(&got, &want)
}

#[test]
fn a_voxel_attends_the_box_around_it() {
    if !crate::common::require_device() {
        return;
    }
    // (bf16 rows below 1: the output rounds at 2^-9, as the weights do)
    for (dtype, bar) in [(Dtype::Bf16, 8e-3), (Dtype::F32, 1e-5)] {
        let worst = worst(dtype);
        eprintln!("{dtype:?}: max |delta| {worst:.3e}");
        assert!(worst < bar, "{dtype:?}: max |delta| {worst}");
    }
}
