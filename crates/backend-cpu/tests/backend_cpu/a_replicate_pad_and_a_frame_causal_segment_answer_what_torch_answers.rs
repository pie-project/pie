//! On the host: a causal conv padding every axis with its edge voxels
//! against torch's `F.pad(x, (1, 1, 1, 1, 2, 0), mode="replicate")` then a
//! stride-2 `conv3d`, and a voxel attention whose frames attend their own and
//! earlier ones against `scaled_dot_product_attention` under that mask.

use backend_cpu::Forward;
use backend_cpu::forward::{StreamLane, StreamStep, Values};
use poem::ops::conv::{self, ConvShape};
use poem::ops::{attn, gather};
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, Weight};
use poem_ir::{InputAxis, PadMode, VoxelSegment};

const C_IN: usize = 8;
const C_OUT: usize = 2;
const TAPS: usize = 27;
const BOX: [u32; 3] = [2, 3, 3];
/// Torch's answer, `[t, h, w, c]`.
const CONV: [f32; 8] = [12.0, -15.0, 0.0, -3.0, -18.0, 15.0, 0.0, -3.0];

const C: usize = 32;
const CLIP: [u32; 3] = [3, 1, 2];
/// Torch's answer in channel 0; channel `c` answers `c / 32` more.
const ATTN: [f32; 6] = [0.522083, 0.544079, 1.825026, 1.927002, 3.655874, 3.830196];

struct Down(Weight);

impl ForwardHybrid for Down {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let g = inputs.grid();
        let x = inputs.input("voxels", Dtype::Bf16, InputAxis::Voxel, C_IN as u32, None);
        let shape = ConvShape::conv3d([3, 3, 3], [2, 2, 2], [2, 1, 1])
            .pad_back([0, 1, 1])
            .causal_pad(2, PadMode::Replicate)
            .space_pad(PadMode::Replicate);
        let (y, to) = conv::conv3d(&x, &g, &self.0, None, shape, None);
        poem::output("y", &y, Some(&to));
    }
}

struct Causal;

impl ForwardHybrid for Causal {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let g = inputs.grid();
        let x = inputs.input("qkv", Dtype::Bf16, InputAxis::Voxel, 3 * C as u32, None);
        let (q, k, v) = gather::split_qkv(&x, C as u32, C as u32);
        let o = attn::voxel_over(&q, &k, &v, &g, VoxelSegment::Causal, (C as f32).powf(-0.5));
        poem::output("y", &o.unwrap(), Some(&g));
    }
}

fn weight() -> Vec<f32> {
    (0..C_OUT * C_IN * TAPS)
        .map(|n| {
            let (o, i, tap) = (n / (C_IN * TAPS), n / TAPS % C_IN, n % TAPS);
            ((o + 2 * i + tap) % 3) as f32 - 1.0
        })
        .collect()
}

fn run(model: &impl ForwardHybrid, input: &'static str, clip: [u32; 3], x: Vec<f32>) -> Vec<f32> {
    let trace = poem::trace_hybrid("pads", model, Platform::Cuda);
    let mut forward = Forward::new(trace, None, &|name: &str, _: usize| {
        if name == "w" { weight() } else { Vec::new() }
    })
    .expect("the weight loads");
    let outs = forward
        .stream(&StreamStep {
            lanes: vec![StreamLane {
                word: 0,
                rows: (clip[0] * clip[1] * clip[2]) as usize,
                clip: Some(clip),
            }],
            inputs: vec![(input, x)],
            tokens: Vec::new(),
        })
        .expect("the step runs");
    match &outs.iter().find(|o| o.name == "y").expect("a `y`").values {
        Values::F32(y) => y.clone(),
        Values::I32(_) => panic!("`y` is a float output"),
    }
}

#[test]
fn a_replicate_padded_conv_answers_what_torch_answers() {
    let w = Weight::sym("w", [C_OUT as u64, (C_IN * TAPS) as u64], Dtype::Bf16)
        .conv_taps_major(C_IN as u32, TAPS as u32);
    let voxels = (BOX[0] * BOX[1] * BOX[2]) as usize;
    let x = (0..voxels * C_IN).map(|n| (n % 5) as f32 - 2.0).collect();
    let got = run(&Down(w), "voxels", BOX, x);
    assert_eq!(got.len(), CONV.len(), "{got:?}");
    for (g, w) in got.iter().zip(CONV) {
        assert!((g - w).abs() <= 0.02 * w.abs().max(1.0), "{got:?}");
    }
}

#[test]
fn a_frame_causal_voxel_attention_answers_what_torch_answers() {
    let rows = (CLIP[0] * CLIP[1] * CLIP[2]) as usize;
    let x = (0..rows)
        .flat_map(|j| {
            let q = [(j + 1) as f32 / 8.0; C];
            let k = [(j as f32 - 2.5) / 8.0; C];
            let v: [f32; C] = std::array::from_fn(|c| j as f32 + c as f32 / 32.0);
            q.into_iter().chain(k).chain(v)
        })
        .collect();
    let got = run(&Causal, "qkv", CLIP, x);
    assert_eq!(got.len(), rows * C, "{got:?}");
    for (row, want) in ATTN.iter().enumerate() {
        for c in 0..C {
            let w = want + c as f32 / 32.0;
            let g = got[row * C + c];
            assert!(
                (g - w).abs() <= 0.02 * w.abs().max(1.0),
                "row {row}: {got:?}"
            );
        }
    }
}
