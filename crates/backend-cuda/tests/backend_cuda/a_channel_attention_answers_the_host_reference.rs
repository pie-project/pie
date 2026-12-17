#![cfg(feature = "device")]
//! `attn.channel` through the engine (`kernels/cuda/attn/channel.cu`): two
//! clips of different sizes, a fire each, answer what backend-cpu's
//! reference answers of the same trace.

use std::path::PathBuf;

use crate::common::bf16_bits;
use backend_cpu::Forward;
use backend_cpu::forward::{StreamLane, StreamStep, Values};
use backend_cuda::serve::{Clips, Seated};
use backend_cuda::{Boot, Graphs, Knobs, Lane, Recording, Shell};
use poem::ops::{attn, gather};
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, Trace, trace_hybrid};
use poem_compiler::{Budget, VoxelLadder};
use poem_ir::InputAxis;

/// Two groups of 32 channels.
const C: usize = 64;
const GROUP: u32 = 32;
const BOXES: [[u32; 3]; 2] = [[1, 24, 24], [1, 5, 7]];

struct Channels;

impl ForwardHybrid for Channels {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let grid = inputs.grid();
        let x = inputs.input("qkv", Dtype::Bf16, InputAxis::Voxel, 3 * C as u32, None);
        let (q, k, v) = gather::split_qkv(&x, C as u32, C as u32);
        poem::output(
            "o",
            &attn::channel(&q, &k, &v, &grid, GROUP).unwrap(),
            Some(&grid),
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
    let dir = std::env::temp_dir().join(format!("pie-channel-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    dir
}

#[test]
fn a_channel_attention_answers_the_host_reference() {
    if !backend_cuda::device::present() {
        eprintln!("skipping the channel attention gate: no CUDA device");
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
        .map(|(i, &b)| drawn(i as u64 + 7, rows(b) * 3 * C))
        .collect();
    let payloads: Vec<Vec<u8>> = clips
        .iter()
        .map(|v| v.iter().flat_map(|&x| bf16_bits(x).to_le_bytes()).collect())
        .collect();

    let trace = trace_hybrid("channels", &Channels, Platform::Cuda);
    let want = host(&trace, &clips);
    let source = ztensor::Source::open(&container).expect("the container opens");
    let contract = poem::import::Builder::new(&source, 1, Platform::Cuda).build();
    drop(source);
    let mut shell = Shell::load(Boot {
        voxels: Some(VoxelLadder::new(4 * 24 * 24, 4)),
        knobs: Knobs {
            pin: Some((Graphs::Off, Some(Recording::Off))),
            ..Knobs::default()
        },
        ..crate::common::boot(trace, &contract, &container, Budget::new(4, 16), 64, 4)
    })
    .expect("the channel attention loads");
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
        }];
        let answered = shell.fire_voxels(&lanes, &fired).expect("the step fires");
        got.extend(answered.iter().flat_map(|(o, _)| o.clone()));
    }
    assert_eq!(got.len(), want.len(), "each clip's rows");
    let worst = got
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    eprintln!("max |delta| {worst:.3e}");
    // (bf16 rows below 1: the output rounds at 2^-9)
    assert!(worst < 4e-3, "max |delta| {worst}");
    let _ = std::fs::remove_dir_all(&dir);
}
