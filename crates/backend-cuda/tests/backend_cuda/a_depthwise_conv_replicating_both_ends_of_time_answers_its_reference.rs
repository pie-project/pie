#![cfg(feature = "device")]
//! On the card: a depthwise conv along time whose taps are spaced 2 apart,
//! reading its first and last frames past both ends of the clip (time
//! padded "replicate" front and back, not causally), against the sum each
//! output frame is (the host's test's reference).

use crate::common::bf16_bits;
use backend_cuda::serve::{Clips, Seated};
use backend_cuda::{Boot, Graphs, Knobs, Lane, Recording, Shell};
use poem::ops::conv::{self, ConvShape};
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, Weight, trace_hybrid};
use poem_compiler::{Budget, VoxelLadder};
use poem_ir::{InputAxis, PadMode};

const C: usize = 3;
const K: usize = 4;
const DILATION: usize = 2;
/// Frames read past the front and past the back.
const FRONT: usize = 2;
const BACK: usize = 4;
const T: usize = 9;

struct Filter(Weight);

impl ForwardHybrid for Filter {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let g = inputs.grid();
        let x = inputs.input("x", Dtype::Bf16, InputAxis::Voxel, C as u32, None);
        let shape = ConvShape::conv3d([K as u32, 1, 1], [1, 1, 1], [FRONT as u32, 0, 0])
            .pad_back([BACK as u32, 0, 0])
            .time_pad(PadMode::Replicate)
            .dilated([DILATION as u32, 1, 1])
            .depthwise();
        let (y, to) = conv::conv3d(&x, &g, &self.0, None, shape, None);
        poem::output("y", &y, Some(&to));
    }
}

fn w(c: usize, k: usize) -> f32 {
    ((c + 2 * k) % 3) as f32 - 1.0
}

fn x(t: usize, c: usize) -> f32 {
    ((3 * t + c) % 7) as f32 - 3.0
}

fn bf16_bytes(values: impl IntoIterator<Item = f32>) -> Vec<u8> {
    values
        .into_iter()
        .flat_map(|v| bf16_bits(v).to_le_bytes())
        .collect()
}

#[test]
fn a_depthwise_conv_replicating_both_ends_of_time_answers_its_reference() {
    if !crate::common::require_device() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("pie-replicate-ends-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    let container = dir.join("w.zt");
    let mut writer = ztensor::Writer::create(&container).expect("the container opens");
    writer
        .add(
            "w",
            vec![C as u64, K as u64],
            ztensor::Leaf::BF16,
            &bf16_bytes((0..C * K).map(|n| w(n / K, n % K))),
        )
        .expect("the weight");
    writer.finish().expect("the container closes");

    let weight = Weight::sym("w", [C as u64, K as u64], Dtype::Bf16);
    let trace = trace_hybrid(
        "replicate both ends",
        &Filter(weight.clone()),
        Platform::Cuda,
    );
    let source = ztensor::Source::open(&container).expect("the container opens");
    let contract = {
        let mut b = poem::import::Builder::new(&source, 1, Platform::Cuda);
        b.read_own(&weight).expect("the weight reads");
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
    let payload = bf16_bytes((0..T * C).map(|n| x(n / C, n % C)));
    let tokens = [0u32];
    let lanes = [Seated::of(Lane {
        slot: 0,
        word: 0,
        tokens: &tokens,
    })];
    let boxes = [[T as u32, 1, 1]];
    let fired = [Clips {
        lane: 0,
        clips: &boxes,
        payload: &payload,
        input: 0,
    }];
    let got = shell.fire_voxels(&lanes, &fired).expect("the model fires")[0]
        .0
        .clone();
    drop(shell);
    let _ = std::fs::remove_dir_all(&dir);

    // The clip and both pads, less the taps' spread, one frame a place the
    // kernel stands: 9 + 2 + 4 - 7 + 1 = 9, as many as the clip's (a
    // stride-1 conv keeping its extent), the first reading past the front
    // and the last past the back, the ends padded unalike.
    let frames = T + FRONT + BACK - ((K - 1) * DILATION + 1) + 1;
    let want: Vec<f32> = (0..frames * C)
        .map(|n| {
            let (t, c) = (n / C, n % C);
            (0..K)
                .map(|k| {
                    let at = (t + k * DILATION).saturating_sub(FRONT).min(T - 1);
                    w(c, k) * x(at, c)
                })
                .sum()
        })
        .collect();
    assert_eq!(got, want);
}
