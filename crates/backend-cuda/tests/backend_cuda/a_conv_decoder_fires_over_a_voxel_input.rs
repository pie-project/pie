#![cfg(feature = "device")]

use std::path::{Path, PathBuf};

use crate::common::bf16_bits;
use backend_cuda::serve::{Clips, Seated};
use backend_cuda::{Boot, Graphs, Knobs, Lane, Recording, Shell};
use poem::ops;
use poem::ops::conv::{self, ConvShape};
use poem::{
    Dtype, ForwardHybrid, Input, Platform, Request, StateRows, Value, Weight, fact, trace_hybrid,
};
use poem_compiler::{Budget, VoxelLadder};
use poem_ir::InputAxis;

const C_IN: usize = 8;
const C_MID: usize = 16;
const C_OUT: usize = 12;
const GROUPS: usize = 4;
const TAPS: usize = 27;
const EPS: f32 = 1e-6;

const BOXES: [[usize; 3]; 2] = [[2, 4, 6], [1, 3, 5]];

struct Decoder {
    conv1: Weight,
    b1: Weight,
    gn_w: Weight,
    gn_b: Weight,
    conv2: Weight,
    b2: Weight,
}

impl Decoder {
    fn new() -> Decoder {
        Decoder {
            conv1: Weight::sym("conv1", [C_MID as u64, (C_IN * TAPS) as u64], Dtype::Bf16)
                .conv_taps_major(C_IN as u32, TAPS as u32),
            b1: Weight::sym("conv1.bias", [C_MID as u64], Dtype::F32),
            gn_w: Weight::sym("norm.weight", [C_MID as u64], Dtype::F32),
            gn_b: Weight::sym("norm.bias", [C_MID as u64], Dtype::F32),
            conv2: Weight::sym("conv2", [C_OUT as u64, (C_MID * TAPS) as u64], Dtype::Bf16)
                .conv_taps_major(C_MID as u32, TAPS as u32),
            b2: Weight::sym("conv2.bias", [C_OUT as u64], Dtype::F32),
        }
    }

    fn weights(&self) -> [&Weight; 6] {
        [
            &self.conv1,
            &self.b1,
            &self.gn_w,
            &self.gn_b,
            &self.conv2,
            &self.b2,
        ]
    }
}

impl ForwardHybrid for Decoder {
    fn states(&self) -> StateRows {
        StateRows::new()
    }
    fn forward(&self, inputs: Input) {
        let (y, g) = self.decode(&inputs);
        poem::output("pixels", &y, Some(&g));
    }
}

/// The decoder in two voxel classes: a `reference` lane's pixels pass a
/// SiLU the `image` lane's do not, so one fire carries clips of both.
struct TwoClasses(Decoder);

impl ForwardHybrid for TwoClasses {
    fn states(&self) -> StateRows {
        StateRows::new()
    }
    fn forward(&self, inputs: Input) {
        inputs
            .recorder()
            .declare_switch("stream", &["image", "reference"]);
        let (y, g) = self.0.decode(&inputs);
        let image = fact::switch_is("stream", "image");
        let y = Value::merge(vec![
            y.on(image.clone()),
            ops::elemwise::silu(&y.on(!image)),
        ]);
        poem::output("pixels", &y, Some(&g));
    }
}

impl Decoder {
    fn decode(&self, inputs: &Input) -> (Value, Value) {
        let g = inputs.grid();
        let x = inputs.input("voxels", Dtype::Bf16, InputAxis::Voxel, C_IN as u32, None);
        let (h, g1) = conv::conv3d(
            &x,
            &g,
            &self.conv1,
            Some(&self.b1),
            ConvShape::same3(),
            None,
        );
        let h = conv::group_norm(&h, &g1, GROUPS as u32, &self.gn_w, &self.gn_b, EPS, true);
        let (h, g2) = conv::upsample_nearest(&h, &g1, [1, 2, 2], false);
        let (h, g3) = conv::conv3d(
            &h,
            &g2,
            &self.conv2,
            Some(&self.b2),
            ConvShape::same3(),
            None,
        );
        conv::pixel_shuffle(&h, &g3, [1, 2, 2])
    }
}

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0
    }

    fn unit(&mut self) -> f32 {
        ((self.next() >> 33) as f32 / (1u64 << 31) as f32) - 0.5
    }
}

fn bf16_round(value: f32) -> f32 {
    f32::from_bits(u32::from(bf16_bits(value)) << 16)
}

fn drawn(lcg: &mut Lcg, n: usize, scale: f32) -> (Vec<f32>, Vec<u8>) {
    let values: Vec<f32> = (0..n).map(|_| bf16_round(lcg.unit() * scale)).collect();
    let bytes = values
        .iter()
        .flat_map(|&v| bf16_bits(v).to_le_bytes())
        .collect();
    (values, bytes)
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

struct Planes {
    conv1: Vec<f32>,
    b1: Vec<f32>,
    gn_w: Vec<f32>,
    gn_b: Vec<f32>,
    conv2: Vec<f32>,
    b2: Vec<f32>,
}

fn write_checkpoint(path: &Path) -> Planes {
    let mut lcg = Lcg(0xd8_c0de);
    let (conv1, conv1_bytes) = drawn(
        &mut lcg,
        C_MID * C_IN * TAPS,
        2.0 / ((C_IN * TAPS) as f32).sqrt(),
    );
    let b1: Vec<f32> = (0..C_MID).map(|_| lcg.unit() * 0.2).collect();
    let gn_w: Vec<f32> = (0..C_MID).map(|_| 1.0 + lcg.unit() * 0.5).collect();
    let gn_b: Vec<f32> = (0..C_MID).map(|_| lcg.unit() * 0.5).collect();
    let (conv2, conv2_bytes) = drawn(
        &mut lcg,
        C_OUT * C_MID * TAPS,
        2.0 / ((C_MID * TAPS) as f32).sqrt(),
    );
    let b2: Vec<f32> = (0..C_OUT).map(|_| lcg.unit() * 0.2).collect();

    let mut writer = ztensor::Writer::create(path).expect("the container opens");
    writer
        .add(
            "conv1",
            vec![C_MID as u64, (C_IN * TAPS) as u64],
            ztensor::Leaf::BF16,
            &conv1_bytes,
        )
        .expect("conv1");
    writer
        .add(
            "conv1.bias",
            vec![C_MID as u64],
            ztensor::Leaf::F32,
            &f32_bytes(&b1),
        )
        .expect("conv1.bias");
    writer
        .add(
            "conv2",
            vec![C_OUT as u64, (C_MID * TAPS) as u64],
            ztensor::Leaf::BF16,
            &conv2_bytes,
        )
        .expect("conv2");
    writer
        .add(
            "conv2.bias",
            vec![C_OUT as u64],
            ztensor::Leaf::F32,
            &f32_bytes(&b2),
        )
        .expect("conv2.bias");
    writer
        .add(
            "norm.bias",
            vec![C_MID as u64],
            ztensor::Leaf::F32,
            &f32_bytes(&gn_b),
        )
        .expect("norm.bias");
    writer
        .add(
            "norm.weight",
            vec![C_MID as u64],
            ztensor::Leaf::F32,
            &f32_bytes(&gn_w),
        )
        .expect("norm.weight");
    writer.finish().expect("the container closes");
    Planes {
        conv1,
        b1,
        gn_w,
        gn_b,
        conv2,
        b2,
    }
}

fn voxels(b: [usize; 3]) -> usize {
    b[0] * b[1] * b[2]
}

fn conv3d_ref(
    x: &[f32],
    b: [usize; 3],
    c_in: usize,
    w: &[f32],
    c_out: usize,
    bias: &[f32],
) -> Vec<f32> {
    let [t, h, wd] = b;
    let mut o = vec![0f32; voxels(b) * c_out];
    for to in 0..t {
        for ho in 0..h {
            for wo in 0..wd {
                let m = (to * h + ho) * wd + wo;
                for n in 0..c_out {
                    let mut acc = bias[n];
                    for it in 0..3 {
                        let ti = to as i64 - 1 + it as i64;
                        if ti < 0 || ti as usize >= t {
                            continue;
                        }
                        for ih in 0..3 {
                            let hi = ho as i64 - 1 + ih as i64;
                            if hi < 0 || hi as usize >= h {
                                continue;
                            }
                            for iw in 0..3 {
                                let wi = wo as i64 - 1 + iw as i64;
                                if wi < 0 || wi as usize >= wd {
                                    continue;
                                }
                                let voxel =
                                    ((ti as usize * h + hi as usize) * wd + wi as usize) * c_in;
                                for c in 0..c_in {
                                    let wk = (((n * c_in + c) * 3 + it) * 3 + ih) * 3 + iw;
                                    acc += x[voxel + c] * w[wk];
                                }
                            }
                        }
                    }
                    o[m * c_out + n] = acc;
                }
            }
        }
    }
    o
}

fn group_norm_silu_ref(
    x: &[f32],
    c: usize,
    groups: usize,
    weight: &[f32],
    bias: &[f32],
) -> Vec<f32> {
    let cg = c / groups;
    let n = x.len() / c;
    let mut y = vec![0f32; x.len()];
    for g in 0..groups {
        let cells = (n * cg) as f64;
        let mut sum = 0f64;
        for v in 0..n {
            for ch in g * cg..(g + 1) * cg {
                sum += f64::from(x[v * c + ch]);
            }
        }
        let mean = sum / cells;
        let mut sq = 0f64;
        for v in 0..n {
            for ch in g * cg..(g + 1) * cg {
                let d = f64::from(x[v * c + ch]) - mean;
                sq += d * d;
            }
        }
        let rstd = 1.0 / (sq / cells + f64::from(EPS)).sqrt();
        for v in 0..n {
            for ch in g * cg..(g + 1) * cg {
                let e = v * c + ch;
                let mut val =
                    (f64::from(x[e]) - mean) * rstd * f64::from(weight[ch]) + f64::from(bias[ch]);
                val /= 1.0 + (-val).exp();
                y[e] = val as f32;
            }
        }
    }
    y
}

fn upsample_ref(x: &[f32], b: [usize; 3], c: usize, f: [usize; 3]) -> (Vec<f32>, [usize; 3]) {
    let ob = [b[0] * f[0], b[1] * f[1], b[2] * f[2]];
    let mut y = vec![0f32; voxels(ob) * c];
    for to in 0..ob[0] {
        for ho in 0..ob[1] {
            for wo in 0..ob[2] {
                let m = (to * ob[1] + ho) * ob[2] + wo;
                let src = ((to / f[0]) * b[1] + ho / f[1]) * b[2] + wo / f[2];
                y[m * c..(m + 1) * c].copy_from_slice(&x[src * c..(src + 1) * c]);
            }
        }
    }
    (y, ob)
}

fn pixel_shuffle_ref(
    x: &[f32],
    b: [usize; 3],
    c_out: usize,
    r: [usize; 3],
) -> (Vec<f32>, [usize; 3]) {
    let vol = r[0] * r[1] * r[2];
    let c_in = c_out * vol;
    let ob = [b[0] * r[0], b[1] * r[1], b[2] * r[2]];
    let mut y = vec![0f32; voxels(ob) * c_out];
    for to in 0..ob[0] {
        for ho in 0..ob[1] {
            for wo in 0..ob[2] {
                let m = (to * ob[1] + ho) * ob[2] + wo;
                let src = ((to / r[0]) * b[1] + ho / r[1]) * b[2] + wo / r[2];
                let block = ((to % r[0]) * r[1] + ho % r[1]) * r[2] + wo % r[2];
                for c in 0..c_out {
                    y[m * c_out + c] = x[src * c_in + c * vol + block];
                }
            }
        }
    }
    (y, ob)
}

fn decode_ref(x: &[f32], b: [usize; 3], p: &Planes) -> (Vec<f32>, [usize; 3]) {
    let round = |v: Vec<f32>| -> Vec<f32> { v.into_iter().map(bf16_round).collect() };
    let h = round(conv3d_ref(x, b, C_IN, &p.conv1, C_MID, &p.b1));
    let h = round(group_norm_silu_ref(&h, C_MID, GROUPS, &p.gn_w, &p.gn_b));
    let (h, b1) = upsample_ref(&h, b, C_MID, [1, 2, 2]);
    let h = round(conv3d_ref(&h, b1, C_MID, &p.conv2, C_OUT, &p.b2));
    let (y, b2) = pixel_shuffle_ref(&h, b1, 3, [1, 2, 2]);
    (round(y), b2)
}

fn scratch() -> PathBuf {
    let dir = std::env::temp_dir().join(format!("pie-d8-decoder-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    dir
}

#[test]
fn a_conv_decoder_fires_over_a_voxel_input_every_case() {
    the_decoder_answers_the_reference_for_two_clips_of_different_boxes(false);
    the_decoder_answers_the_reference_for_two_clips_of_different_boxes(true);
}

/// With `classes`, the two clips' lanes fall in two voxel classes of one
/// fire (`image`, `reference`), each laid out and answered by its own.
fn the_decoder_answers_the_reference_for_two_clips_of_different_boxes(classes: bool) {
    if !crate::common::require_device() {
        return;
    }
    let dir = scratch();
    let container = dir.join("decoder.zt");
    let planes = write_checkpoint(&container);

    let decoder = Decoder::new();
    let trace = if classes {
        trace_hybrid(
            "d8-decoder-classes",
            &TwoClasses(Decoder::new()),
            Platform::Cuda,
        )
    } else {
        trace_hybrid("d8-decoder", &decoder, Platform::Cuda)
    };
    let streams = if classes {
        ["image", "reference"].map(|stream| {
            trace
                .facts
                .word(&Request::new(1, false).switched("stream", stream))
        })
    } else {
        [0, 0]
    };
    let source = ztensor::Source::open(&container).expect("the container opens");
    let contract = {
        let mut b = poem::import::Builder::new(&source, 1, Platform::Cuda);
        for w in decoder.weights() {
            b.read_own(w)
                .unwrap_or_else(|why| panic!("`{}`: {why}", w.name));
        }
        b.build().expect("the contract builds")
    };
    drop(source);

    let max_voxels: u32 = (BOXES.iter().map(|b| voxels(*b) as u32).sum::<u32>() + 8) * 16;
    let mut shell = Shell::load(Boot {
        voxels: Some(VoxelLadder::new(max_voxels, 4)),
        knobs: Knobs {
            pin: Some((Graphs::Off, Some(Recording::Off))),
            ..Knobs::default()
        },
        ..crate::common::boot(trace, &contract, &container, Budget::new(4, 16), 64, 4)
    })
    .expect("the decoder loads");
    shell.open(0).expect("slot 0 opens");
    shell.open(1).expect("slot 1 opens");

    let mut lcg = Lcg(0xc11d);
    let inputs: Vec<(Vec<f32>, Vec<u8>)> = BOXES
        .iter()
        .map(|b| drawn(&mut lcg, voxels(*b) * C_IN, 1.0))
        .collect();
    let tokens = [0u32];
    let lanes = [
        Seated::of(Lane {
            slot: 0,
            word: streams[0],
            tokens: &tokens,
        }),
        Seated::of(Lane {
            slot: 1,
            word: streams[1],
            tokens: &tokens,
        }),
    ];
    let clips = [
        Clips {
            lane: 0,
            clips: &[[BOXES[0][0] as u32, BOXES[0][1] as u32, BOXES[0][2] as u32]],
            payload: &inputs[0].1,
            input: 0,
        },
        Clips {
            lane: 1,
            clips: &[[BOXES[1][0] as u32, BOXES[1][1] as u32, BOXES[1][2] as u32]],
            payload: &inputs[1].1,
            input: 0,
        },
    ];
    let answered = shell
        .fire_voxels(&lanes, &clips)
        .expect("the decoder fires");
    assert_eq!(answered.len(), 2, "one answer per submitted lane");

    let mut worst = 0f32;
    for (lane, (got, boxes)) in answered.iter().enumerate() {
        let (want, want_box) = decode_ref(&inputs[lane].0, BOXES[lane], &planes);
        let want: Vec<f32> = if classes && lane == 1 {
            want.into_iter()
                .map(|v| bf16_round(v / (1.0 + (-v).exp())))
                .collect()
        } else {
            want
        };
        assert_eq!(
            boxes,
            &vec![[want_box[0] as u32, want_box[1] as u32, want_box[2] as u32]],
            "lane {lane}'s clip comes back at the output resolution"
        );
        assert_eq!(
            got.len(),
            want.len(),
            "lane {lane}: one pixel row per output voxel, 3 wide"
        );
        let mut sum = 0f32;
        let mut spread = 0f32;
        for (g, w) in got.iter().zip(&want) {
            let err = (g - w).abs();
            worst = worst.max(err);
            sum += err;
            spread = spread.max(w.abs());
        }
        let mean = sum / want.len() as f32;
        let live = got.iter().filter(|v| v.abs() > 0.05).count();
        assert!(
            live * 4 > got.len(),
            "lane {lane}: the pixels came back mostly zero ({live} of {} live), which is a \
             readout of the wrong rectangle, not a decode",
            got.len()
        );
        eprintln!(
            "lane {lane}: first pixels {:?} vs {:?}",
            &got[..6],
            &want[..6]
        );
        eprintln!(
            "lane {lane}: box {:?} -> {:?}, {} pixel rows, max |err| {worst:.4}, mean {mean:.5}, spread {spread:.3}",
            BOXES[lane],
            want_box,
            got.len() / 3
        );
        assert!(
            mean < 1e-2 && worst < 6e-2,
            "lane {lane} drifts from the reference: max {worst}, mean {mean}"
        );
    }
    drop(shell);
    let _ = std::fs::remove_dir_all(&dir);
}
