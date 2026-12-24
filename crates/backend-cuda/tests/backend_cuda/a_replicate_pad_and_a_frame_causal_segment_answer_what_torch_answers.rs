#![cfg(feature = "device")]
//! On the card: a causal conv padding every axis with its edge voxels, and a
//! voxel attention whose frames attend their own and earlier ones, against
//! torch's answers (the host's test's tables).

use crate::common::bf16_bits;
use backend_cuda::serve::{Clips, Seated};
use backend_cuda::{Boot, Graphs, Knobs, Lane, Recording, Shell};
use poem::ops::conv::{self, ConvShape};
use poem::ops::{attn, gather};
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, Weight, trace_hybrid};
use poem_compiler::{Budget, VoxelLadder};
use poem_ir::{InputAxis, PadMode, VoxelSegment};

const C_IN: usize = 8;
const C_OUT: usize = 2;
const TAPS: usize = 27;
const BOX: [u32; 3] = [2, 3, 3];
/// Torch's `conv3d` over `F.pad(x, (1, 1, 1, 1, 2, 0), mode="replicate")`
/// at stride 2, `[t, h, w, c]`.
const CONV: [f32; 8] = [12.0, -15.0, 0.0, -3.0, -18.0, 15.0, 0.0, -3.0];

const C: usize = 32;
const CLIP: [u32; 3] = [3, 1, 2];
/// Torch's frame-causal `scaled_dot_product_attention` in channel 0;
/// channel `c` answers `c / 32` more.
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

fn bf16_bytes(values: impl IntoIterator<Item = f32>) -> Vec<u8> {
    values
        .into_iter()
        .flat_map(|v| bf16_bits(v).to_le_bytes())
        .collect()
}

/// `model`'s answer to one clip of `x`, its weight `w` where it reads one.
fn fire(model: &impl ForwardHybrid, w: Option<&Weight>, clip: [u32; 3], x: &[f32]) -> Vec<f32> {
    // A directory of this call's own: the tests of one process fire beside
    // each other, and each clears its directory before it writes.
    static CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let call = CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("pie-pads-{}-{call}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    let container = dir.join("w.zt");
    let mut writer = ztensor::Writer::create(&container).expect("the container opens");
    let weight = (0..C_OUT * C_IN * TAPS).map(|n| {
        let (o, i, tap) = (n / (C_IN * TAPS), n / TAPS % C_IN, n % TAPS);
        ((o + 2 * i + tap) % 3) as f32 - 1.0
    });
    writer
        .add(
            "w",
            vec![C_OUT as u64, (C_IN * TAPS) as u64],
            ztensor::Leaf::BF16,
            &bf16_bytes(weight),
        )
        .expect("the weight");
    writer.finish().expect("the container closes");

    let trace = trace_hybrid("pads", model, Platform::Cuda);
    let source = ztensor::Source::open(&container).expect("the container opens");
    let contract = {
        let mut b = poem::import::Builder::new(&source, 1, Platform::Cuda);
        if let Some(w) = w {
            b.read_own(w).expect("the weight reads");
        }
        b.build().expect("the contract builds")
    };
    drop(source);
    let mut shell = Shell::load(Boot {
        voxels: Some(VoxelLadder::new(256, 4)),
        knobs: Knobs {
            pin: Some((Graphs::Off, Some(Recording::Off))),
            ..Knobs::default()
        },
        ..crate::common::boot(trace, &contract, &container, Budget::new(4, 16), 64, 4)
    })
    .expect("the model loads");
    shell.open(0).expect("slot 0 opens");
    let payload = bf16_bytes(x.iter().copied());
    let tokens = [0u32];
    let lanes = [Seated::of(Lane {
        slot: 0,
        word: 0,
        tokens: &tokens,
    })];
    let boxes = [clip];
    let fired = [Clips {
        lane: 0,
        clips: &boxes,
        payload: &payload,
        input: 0,
    }];
    let answered = shell.fire_voxels(&lanes, &fired).expect("the model fires");
    drop(shell);
    let _ = std::fs::remove_dir_all(&dir);
    answered[0].0.clone()
}

#[test]
fn a_replicate_padded_conv_answers_what_torch_answers() {
    if !crate::common::require_device() {
        return;
    }
    let w = Weight::sym("w", [C_OUT as u64, (C_IN * TAPS) as u64], Dtype::Bf16)
        .conv_taps_major(C_IN as u32, TAPS as u32);
    let voxels = (BOX[0] * BOX[1] * BOX[2]) as usize;
    let x: Vec<f32> = (0..voxels * C_IN).map(|n| (n % 5) as f32 - 2.0).collect();
    let got = fire(&Down(w.clone()), Some(&w), BOX, &x);
    assert_eq!(got.len(), CONV.len(), "{got:?}");
    for (g, w) in got.iter().zip(CONV) {
        assert!((g - w).abs() <= 0.02 * w.abs().max(1.0), "{got:?}");
    }
}

#[test]
fn a_frame_causal_voxel_attention_answers_what_torch_answers() {
    if !crate::common::require_device() {
        return;
    }
    let rows = (CLIP[0] * CLIP[1] * CLIP[2]) as usize;
    let x: Vec<f32> = (0..rows)
        .flat_map(|j| {
            let q = [(j + 1) as f32 / 8.0; C];
            let k = [(j as f32 - 2.5) / 8.0; C];
            let v: [f32; C] = std::array::from_fn(|c| j as f32 + c as f32 / 32.0);
            q.into_iter().chain(k).chain(v)
        })
        .collect();
    let got = fire(&Causal, None, CLIP, &x);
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
