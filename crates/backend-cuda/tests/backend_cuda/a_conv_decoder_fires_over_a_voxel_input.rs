#![cfg(feature = "device")]

use std::path::{Path, PathBuf};

use crate::common::bf16_bits;
use backend_cuda::serve::{Clips, Seated};
use backend_cuda::{Boot, Graphs, Knobs, Lane, Recording, Shell};
use poem::ops::conv::{self, ConvShape};
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, Weight, trace_hybrid};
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
        let (y, g4) = conv::pixel_shuffle(&h, &g3, [1, 2, 2]);
        poem::output("pixels", &y, Some(&g4));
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
    the_decoder_answers_the_reference_for_two_clips_of_different_boxes();
    a_causal_conv_carries_its_frames_across_fires_in_the_lanes_slot();
}

fn the_decoder_answers_the_reference_for_two_clips_of_different_boxes() {
    if !backend_cuda::device::present() {
        eprintln!("skipping the conv decoder gate: no CUDA device");
        return;
    }
    let dir = scratch();
    let container = dir.join("decoder.zt");
    let planes = write_checkpoint(&container);

    let decoder = Decoder::new();
    let trace = trace_hybrid("d8-decoder", &decoder, Platform::Cuda);
    let source = ztensor::Source::open(&container).expect("the container opens");
    let contract = {
        let mut b = poem::import::Builder::new(&source, 1, Platform::Cuda);
        for w in decoder.weights() {
            b.read_own(w)
                .unwrap_or_else(|why| panic!("`{}`: {why}", w.name));
        }
        b.build()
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
            word: 0,
            tokens: &tokens,
        }),
        Seated::of(Lane {
            slot: 1,
            word: 0,
            tokens: &tokens,
        }),
    ];
    let clips = [
        Clips {
            lane: 0,
            clips: &[[BOXES[0][0] as u32, BOXES[0][1] as u32, BOXES[0][2] as u32]],
            payload: &inputs[0].1,
        },
        Clips {
            lane: 1,
            clips: &[[BOXES[1][0] as u32, BOXES[1][1] as u32, BOXES[1][2] as u32]],
            payload: &inputs[1].1,
        },
    ];
    let answered = shell
        .fire_voxels(&lanes, &clips)
        .expect("the decoder fires");
    assert_eq!(answered.len(), 2, "one answer per submitted lane");

    let mut worst = 0f32;
    for (lane, (got, boxes)) in answered.iter().enumerate() {
        let (want, want_box) = decode_ref(&inputs[lane].0, BOXES[lane], &planes);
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

const FRAMES: usize = 2;

const PLANE_MAX: usize = 4 * 6;

struct Causal {
    conv: Weight,
    bias: Weight,
}

impl Causal {
    fn new() -> Causal {
        Causal {
            conv: Weight::sym("conv", [C_MID as u64, (C_IN * TAPS) as u64], Dtype::Bf16)
                .conv_taps_major(C_IN as u32, TAPS as u32),
            bias: Weight::sym("conv.bias", [C_MID as u64], Dtype::F32),
        }
    }
}

impl ForwardHybrid for Causal {
    fn states(&self) -> StateRows {
        let mut spec = StateRows::new();
        spec.state(
            "conv.cache",
            [(FRAMES * PLANE_MAX) as u64, C_IN as u64],
            Dtype::Bf16,
        );
        spec
    }
    fn forward(&self, inputs: Input) {
        let g = inputs.grid();
        let x = inputs.input("voxels", Dtype::Bf16, InputAxis::Voxel, C_IN as u32, None);
        let cache = inputs.state("conv.cache");
        let (y, g1) = conv::conv3d(
            &x,
            &g,
            &self.conv,
            Some(&self.bias),
            ConvShape::same3().causal(poem_ir::TimePad::Zero),
            Some(cache),
        );
        poem::output("pixels", &y, Some(&g1));
    }
}

fn causal_conv3d_ref(
    x: &[f32],
    front: &[f32],
    b: [usize; 3],
    c_in: usize,
    w: &[f32],
    c_out: usize,
    bias: &[f32],
) -> Vec<f32> {
    let [t, h, wd] = b;
    let plane = h * wd;
    let mut o = vec![0f32; voxels(b) * c_out];
    for to in 0..t {
        for ho in 0..h {
            for wo in 0..wd {
                let m = (to * h + ho) * wd + wo;
                for n in 0..c_out {
                    let mut acc = bias[n];
                    for it in 0..3 {
                        let ti = to as i64 - FRAMES as i64 + it as i64;
                        let frame: &[f32] = if ti < 0 {
                            let f = (ti + FRAMES as i64) as usize;
                            &front[f * plane * c_in..(f + 1) * plane * c_in]
                        } else {
                            &x[ti as usize * plane * c_in..(ti as usize + 1) * plane * c_in]
                        };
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
                                let voxel = (hi as usize * wd + wi as usize) * c_in;
                                for c in 0..c_in {
                                    let wk = (((n * c_in + c) * 3 + it) * 3 + ih) * 3 + iw;
                                    acc += frame[voxel + c] * w[wk];
                                }
                            }
                        }
                    }
                    o[m * c_out + n] = bf16_round(acc);
                }
            }
        }
    }
    o
}

fn close(lane: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{lane}: one row per output voxel");
    let worst = got
        .iter()
        .zip(want)
        .map(|(g, w)| (g - w).abs())
        .fold(0f32, f32::max);
    let mean = got
        .iter()
        .zip(want)
        .map(|(g, w)| (g - w).abs())
        .sum::<f32>()
        / want.len() as f32;
    eprintln!("{lane}: max |err| {worst:.4}, mean {mean:.5}");
    assert!(
        mean < 1e-2 && worst < 6e-2,
        "{lane} drifts: max {worst}, mean {mean}"
    );
}

fn a_causal_conv_carries_its_frames_across_fires_in_the_lanes_slot() {
    if !backend_cuda::device::present() {
        eprintln!("skipping the causal conv gate: no CUDA device");
        return;
    }
    let dir = scratch();
    let container = dir.join("causal.zt");
    let mut lcg = Lcg(0xca_5a1);
    let (conv, conv_bytes) = drawn(
        &mut lcg,
        C_MID * C_IN * TAPS,
        2.0 / ((C_IN * TAPS) as f32).sqrt(),
    );
    let bias: Vec<f32> = (0..C_MID).map(|_| lcg.unit() * 0.2).collect();
    {
        let mut writer = ztensor::Writer::create(&container).expect("the container opens");
        writer
            .add(
                "conv",
                vec![C_MID as u64, (C_IN * TAPS) as u64],
                ztensor::Leaf::BF16,
                &conv_bytes,
            )
            .expect("conv");
        writer
            .add(
                "conv.bias",
                vec![C_MID as u64],
                ztensor::Leaf::F32,
                &f32_bytes(&bias),
            )
            .expect("conv.bias");
        writer.finish().expect("closes");
    }

    let causal = Causal::new();
    let trace = trace_hybrid("d8-causal", &causal, Platform::Cuda);
    let source = ztensor::Source::open(&container).expect("opens");
    let contract = {
        let mut b = poem::import::Builder::new(&source, 1, Platform::Cuda);
        for w in [&causal.conv, &causal.bias] {
            b.read_own(w)
                .unwrap_or_else(|why| panic!("`{}`: {why}", w.name));
        }
        b.build()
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
    .expect("the causal text loads");
    shell.open(0).expect("slot 0 opens");
    shell.open(1).expect("slot 1 opens");

    let big = [4usize, 4, 6];
    let tile = [2usize, 4, 6];
    let small = [1usize, 3, 5];
    let plane = big[1] * big[2];
    let (whole, _) = drawn(&mut lcg, voxels(big) * C_IN, 1.0);
    let (other, other_bytes) = drawn(&mut lcg, voxels(small) * C_IN, 1.0);
    let half = voxels(tile) * C_IN;
    let first_bytes: Vec<u8> = whole[..half]
        .iter()
        .flat_map(|&v| bf16_bits(v).to_le_bytes())
        .collect();
    let second_bytes: Vec<u8> = whole[half..]
        .iter()
        .flat_map(|&v| bf16_bits(v).to_le_bytes())
        .collect();
    let zeros = vec![0f32; FRAMES * plane * C_IN];
    let want_first = causal_conv3d_ref(&whole[..half], &zeros, tile, C_IN, &conv, C_MID, &bias);
    let want_second = causal_conv3d_ref(
        &whole[half..],
        &whole[..half],
        tile,
        C_IN,
        &conv,
        C_MID,
        &bias,
    );
    let cold_second = causal_conv3d_ref(&whole[half..], &zeros, tile, C_IN, &conv, C_MID, &bias);
    assert!(
        want_second
            .iter()
            .zip(&cold_second)
            .any(|(warm, cold)| (warm - cold).abs() > 0.1),
        "the front frames change the second tile's answer"
    );
    let want_other = causal_conv3d_ref(
        &other,
        &vec![0f32; FRAMES * small[1] * small[2] * C_IN],
        small,
        C_IN,
        &conv,
        C_MID,
        &bias,
    );

    let tokens = [0u32];
    let lane = |slot: u32| {
        Seated::of(Lane {
            slot,
            word: 0,
            tokens: &tokens,
        })
    };
    let boxed = |b: [usize; 3]| [[b[0] as u32, b[1] as u32, b[2] as u32]];
    let tile_box = boxed(tile);
    let small_box = boxed(small);

    let answered = shell
        .fire_voxels(
            &[lane(0)],
            &[Clips {
                lane: 0,
                clips: &tile_box,
                payload: &first_bytes,
            }],
        )
        .expect("the first tile fires");
    close("first tile", &answered[0].0, &want_first);

    let answered = shell
        .fire_voxels(
            &[lane(0), lane(1)],
            &[
                Clips {
                    lane: 0,
                    clips: &tile_box,
                    payload: &second_bytes,
                },
                Clips {
                    lane: 1,
                    clips: &small_box,
                    payload: &other_bytes,
                },
            ],
        )
        .expect("the second fire fires");
    close("second tile", &answered[0].0, &want_second);
    close("fresh clip beside it", &answered[1].0, &want_other);

    shell.open(0).expect("slot 0 reopens");
    let answered = shell
        .fire_voxels(
            &[lane(0)],
            &[Clips {
                lane: 0,
                clips: &tile_box,
                payload: &first_bytes,
            }],
        )
        .expect("the reopened slot fires");
    close("reopened slot", &answered[0].0, &want_first);

    drop(shell);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn scaled_voxels_upsample_clamp_and_downsample_layernorm_preserve_every_row() {
    if !backend_cuda::device::present() {
        eprintln!("skipping scaled voxel regression test: no CUDA device");
        return;
    }
    use poem::ops::elemwise as ew;

    // 1. Upsampled `VoxelsScaled(16, 1)` + `fused.clamp` (Wan2.2 VAE regression:
    //    previously `plane_fan` divided `rows / input_voxels`, launching only 64
    //    blocks instead of 1024 and leaving rows 64..1024 unclamped / zeroed).
    struct UpClamp;
    impl ForwardHybrid for UpClamp {
        fn states(&self) -> StateRows {
            StateRows::new()
        }
        fn forward(&self, inputs: Input) {
            let g = inputs.grid();
            let x = inputs.input("voxels", Dtype::Bf16, InputAxis::Voxel, 4, None);
            let (h, g1) = conv::upsample_nearest(&x, &g, [1, 2, 2], false);
            let (h, g2) = conv::upsample_nearest(&h, &g1, [1, 2, 2], false);
            let xf = ew::cast(&h, Dtype::F32);
            let lo = ew::fill(&xf, -0.5);
            let hi = ew::fill(&xf, 0.5);
            let clamped = ew::cast(&ew::min(&ew::max(&xf, &lo), &hi), Dtype::Bf16);
            poem::output("pixels", &clamped, Some(&g2));
        }
    }

    let dir = std::env::temp_dir().join(format!(
        "pie-scaled-voxels-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create scaled voxels dir");
    let empty_zt = dir.join("empty.zt");
    {
        let writer = ztensor::Writer::create(&empty_zt).expect("create empty zt");
        writer.finish().expect("close empty zt");
    }
    let trace_up = trace_hybrid("scaled-up-clamp", &UpClamp, Platform::Cuda);
    let source = ztensor::Source::open(&empty_zt).expect("open empty zt");
    let contract_up = poem::import::Builder::new(&source, 1, Platform::Cuda).build();
    drop(source);

    let mut shell_up = Shell::load(Boot {
        voxels: Some(VoxelLadder::new(2048, 4)),
        ..crate::common::boot(trace_up, &contract_up, &empty_zt, Budget::new(4, 16), 64, 4)
    })
    .expect("load UpClamp");
    shell_up.open(0).expect("open slot 0");

    let mut lcg = Lcg(0x5ca1_ed01);
    let in_box = [1usize, 8, 8];
    let (x_vals, x_bytes) = drawn(&mut lcg, voxels(in_box) * 4, 3.0);
    let (u1, b1) = upsample_ref(&x_vals, in_box, 4, [1, 2, 2]);
    let (u2, b2) = upsample_ref(&u1, b1, 4, [1, 2, 2]);
    let want_up: Vec<f32> = u2.iter().map(|&v| v.clamp(-0.5, 0.5)).collect();
    assert_eq!(voxels(b2), 1024);

    let tokens = [0u32];
    let clips_up = [[in_box[0] as u32, in_box[1] as u32, in_box[2] as u32]];
    let out_up = shell_up
        .fire_voxels(
            &[Seated::of(Lane {
                slot: 0,
                word: 0,
                tokens: &tokens,
            })],
            &[Clips {
                lane: 0,
                clips: &clips_up,
                payload: &x_bytes,
            }],
        )
        .expect("UpClamp fires");
    assert_eq!(out_up[0].1, vec![[1, 32, 32]]);
    close("upsample_16x_clamp", &out_up[0].0, &want_up);
    drop(shell_up);

    // 2. Downsampled `VoxelsScaled(1, 16)` + `fused.layernorm` + `upsample_nearest`
    //    (SAM2.1 regression: previously `fused.layernorm` launched unscaled `span.rows`
    //    blocks on the 16x-smaller buffer, overflowing into live grid slots).
    struct DownNormUp {
        ln_w: Weight,
        ln_b: Weight,
    }
    impl ForwardHybrid for DownNormUp {
        fn states(&self) -> StateRows {
            StateRows::new()
        }
        fn forward(&self, inputs: Input) {
            let g = inputs.grid();
            let x = inputs.input("voxels", Dtype::Bf16, InputAxis::Voxel, 16, None);
            let (h, g1) = conv::avg_down(&x, &g, [1, 2, 2], 4);
            let (h, g2) = conv::avg_down(&h, &g1, [1, 2, 2], 4);
            let xf = ew::cast(&h, Dtype::F32);
            let inv = ew::fill(&xf, 1.0 / 16.0);
            let mean = ew::mul(&ew::reduce_sum(&xf, poem_ir::ReduceAxis::Row), &inv);
            let centered = ew::sub(&xf, &mean);
            let var = ew::mul(
                &ew::reduce_sum(&ew::mul(&centered, &centered), poem_ir::ReduceAxis::Row),
                &inv,
            );
            let eps = ew::fill(&var, 1e-6);
            let rstd = ew::unary(&ew::add(&var, &eps), poem_ir::UnaryOp::Rsqrt);
            let wv = ew::cast(&ew::weight_val(&xf, &self.ln_w), Dtype::F32);
            let bv = ew::cast(&ew::weight_val(&xf, &self.ln_b), Dtype::F32);
            let normed = ew::cast(
                &ew::add(&ew::mul(&ew::mul(&centered, &rstd), &wv), &bv),
                Dtype::Bf16,
            );
            let (y, g3) = conv::upsample_nearest(&normed, &g2, [1, 2, 2], false);
            poem::output("pixels", &y, Some(&g3));
        }
    }

    let ln_w: Vec<f32> = (0..16).map(|i| 0.8 + 0.03 * i as f32).collect();
    let ln_b: Vec<f32> = (0..16).map(|i| -0.2 + 0.025 * i as f32).collect();
    let dn_zt = dir.join("down_norm.zt");
    {
        let mut writer = ztensor::Writer::create(&dn_zt).expect("create dn zt");
        writer
            .add("ln.b", vec![16], ztensor::Leaf::F32, &f32_bytes(&ln_b))
            .expect("ln.b");
        writer
            .add("ln.w", vec![16], ztensor::Leaf::F32, &f32_bytes(&ln_w))
            .expect("ln.w");
        writer.finish().expect("close dn zt");
    }
    let dn = DownNormUp {
        ln_w: Weight::sym("ln.w", [16], Dtype::F32),
        ln_b: Weight::sym("ln.b", [16], Dtype::F32),
    };
    let trace_dn = trace_hybrid("scaled-down-norm", &dn, Platform::Cuda);
    let source = ztensor::Source::open(&dn_zt).expect("open dn zt");
    let contract_dn = {
        let mut b = poem::import::Builder::new(&source, 1, Platform::Cuda);
        b.read_own(&dn.ln_w).expect("read ln.w");
        b.read_own(&dn.ln_b).expect("read ln.b");
        b.build()
    };
    drop(source);

    let mut shell_dn = Shell::load(Boot {
        voxels: Some(VoxelLadder::new(2048, 4)),
        ..crate::common::boot(trace_dn, &contract_dn, &dn_zt, Budget::new(4, 16), 64, 4)
    })
    .expect("load DownNormUp");
    shell_dn.open(0).expect("open slot 0");

    let dn_box = [1usize, 32, 32];
    let (dn_x, dn_bytes) = drawn(&mut lcg, voxels(dn_box) * 16, 1.5);
    let avg_down_ref = |inp: &[f32], b: [usize; 3], c: usize| -> (Vec<f32>, [usize; 3]) {
        let [t, h, w] = b;
        let ob = [t, h / 2, w / 2];
        let mut out = vec![0f32; voxels(ob) * c];
        for ti in 0..t {
            for hi in 0..ob[1] {
                for wi in 0..ob[2] {
                    let oidx = ((ti * ob[1] + hi) * ob[2] + wi) * c;
                    for ch in 0..c {
                        let mut s = 0.0f32;
                        for dh in 0..2 {
                            for dw in 0..2 {
                                let iidx = ((ti * h + hi * 2 + dh) * w + wi * 2 + dw) * c + ch;
                                s += inp[iidx];
                            }
                        }
                        out[oidx + ch] = s * 0.25;
                    }
                }
            }
        }
        (out, ob)
    };
    let (d1, db1) = avg_down_ref(&dn_x, dn_box, 16);
    let (d2, db2) = avg_down_ref(&d1, db1, 16);
    let mut normed_ref = vec![0f32; d2.len()];
    for r in 0..voxels(db2) {
        let row = &d2[r * 16..(r + 1) * 16];
        let mean: f32 = row.iter().sum::<f32>() / 16.0;
        let var: f32 = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / 16.0;
        let inv_std = 1.0 / (var + 1e-6).sqrt();
        for c in 0..16 {
            normed_ref[r * 16 + c] = (row[c] - mean) * inv_std * ln_w[c] + ln_b[c];
        }
    }
    let (want_dn, want_dn_box) = upsample_ref(&normed_ref, db2, 16, [1, 2, 2]);
    assert_eq!(want_dn_box, [1, 16, 16]);

    let clips_dn = [[dn_box[0] as u32, dn_box[1] as u32, dn_box[2] as u32]];
    let out_dn = shell_dn
        .fire_voxels(
            &[Seated::of(Lane {
                slot: 0,
                word: 0,
                tokens: &tokens,
            })],
            &[Clips {
                lane: 0,
                clips: &clips_dn,
                payload: &dn_bytes,
            }],
        )
        .expect("DownNormUp fires without corrupting grids");
    assert_eq!(out_dn[0].1, vec![[1, 16, 16]]);
    close("downsample_16x_layernorm_upsample", &out_dn[0].0, &want_dn);

    drop(shell_dn);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Regression test: strided causal convs (`k = 2*r, stride = r`)
/// using explicit `pad[0] = k - stride = r` with `causal_t = true` (`causal_pad`)
/// must preserve cross-fire streaming frame caches so two consecutive fires over
/// `[T1, 1, 1]` and `[T2, 1, 1]` match a single-shot causal conv over `[T1 + T2, 1, 1]`.
#[test]
fn strided_causal_conv_with_k_minus_stride_pad_preserves_streaming_frame_cache() {
    if !backend_cuda::device::present() {
        eprintln!("skipping streaming strided causal conv gate: no CUDA device");
        return;
    }
    const K_T: usize = 4;
    const STRIDE_T: usize = 2;
    const PAD_T: usize = K_T - STRIDE_T; // 2
    const CH_IN: usize = 8;
    const CH_OUT: usize = 8;

    struct StridedCausal {
        conv: Weight,
        bias: Weight,
    }
    impl StridedCausal {
        fn new() -> Self {
            Self {
                conv: Weight::sym("down.weight", [CH_OUT as u64, (CH_IN * K_T) as u64], Dtype::Bf16)
                    .conv_taps_major(CH_IN as u32, K_T as u32),
                bias: Weight::sym("down.bias", [CH_OUT as u64], Dtype::F32),
            }
        }
        fn weights(&self) -> Vec<&Weight> {
            vec![&self.conv, &self.bias]
        }
    }
    impl ForwardHybrid for StridedCausal {
        fn states(&self) -> StateRows {
            let mut spec = StateRows::new();
            spec.state("down.cache", [PAD_T as u64, CH_IN as u64], Dtype::Bf16);
            spec
        }
        fn forward(&self, inputs: Input) {
            let g = inputs.grid();
            let x = inputs.input("audio", Dtype::Bf16, InputAxis::Voxel, CH_IN as u32, None);
            let cache = inputs.state("down.cache");
            let shape = ConvShape::conv3d([K_T as u32, 1, 1], [STRIDE_T as u32, 1, 1], [0, 0, 0])
                .causal_pad(PAD_T as u32, poem_ir::TimePad::Zero);
            let (y, g1) = conv::conv3d(&x, &g, &self.conv, Some(&self.bias), shape, Some(cache));
            poem::output("features", &y, Some(&g1));
        }
    }

    let dir = std::env::temp_dir().join(format!(
        "pie-strided-causal-{}-{}",
        std::process::id(),
        0x57_1deu64
    ));
    let _ = std::fs::create_dir_all(&dir);
    let ckpt = dir.join("strided_causal.zt");
    let mut lcg = Lcg(0x57_1de);
    let (w, w_bytes) = drawn(&mut lcg, CH_OUT * CH_IN * K_T, 0.5);
    let (bias, _) = drawn(&mut lcg, CH_OUT, 0.2);
    let bias_bytes: Vec<u8> = bias.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut wr = ztensor::Writer::create(&ckpt).expect("create strided causal ckpt");
    wr.add("down.bias", vec![CH_OUT as u64], ztensor::Leaf::F32, &bias_bytes)
        .unwrap();
    wr.add(
        "down.weight",
        vec![CH_OUT as u64, (CH_IN * K_T) as u64],
        ztensor::Leaf::BF16,
        &w_bytes,
    )
    .unwrap();
    wr.finish().unwrap();

    let model = StridedCausal::new();
    let trace = trace_hybrid("strided-causal", &model, Platform::Cuda);
    let source = ztensor::Source::open(&ckpt).unwrap();
    let contract = {
        let mut b = poem::import::Builder::new(&source, 1, Platform::Cuda);
        for wt in model.weights() {
            b.read_own(wt).unwrap();
        }
        b.build()
    };
    drop(source);

    let mut shell = Shell::load(Boot {
        voxels: Some(VoxelLadder::new(64, 4)),
        knobs: Knobs {
            pin: Some((Graphs::Off, Some(Recording::Off))),
            ..Knobs::default()
        },
        ..crate::common::boot(trace, &contract, &ckpt, Budget::new(4, 16), 64, 4)
    })
    .expect("strided causal loads");

    let (full_x, full_bytes) = drawn(&mut lcg, 12 * CH_IN, 0.8);
    let half_bytes = 6 * CH_IN * 2;
    let tokens = [0u32];

    // Reference: single-shot causal conv over all 12 frames on slot 0.
    shell.open(0).unwrap();
    let one_shot = shell
        .fire_voxels(
            &[Seated::of(Lane {
                slot: 0,
                word: 0,
                tokens: &tokens,
            })],
            &[Clips {
                lane: 0,
                clips: &[[12, 1, 1]],
                payload: &full_bytes,
            }],
        )
        .expect("one-shot strided causal fires");
    assert_eq!(one_shot[0].1, vec![[6, 1, 1]]);

    // Streaming: two consecutive 6-frame fires on slot 1 carrying PAD_T=2 cached frames.
    shell.open(1).unwrap();
    let c0 = shell
        .fire_voxels(
            &[Seated::of(Lane {
                slot: 1,
                word: 0,
                tokens: &tokens,
            })],
            &[Clips {
                lane: 0,
                clips: &[[6, 1, 1]],
                payload: &full_bytes[..half_bytes],
            }],
        )
        .expect("streaming chunk 0 fires");
    let c1 = shell
        .fire_voxels(
            &[Seated::of(Lane {
                slot: 1,
                word: 0,
                tokens: &tokens,
            })],
            &[Clips {
                lane: 0,
                clips: &[[6, 1, 1]],
                payload: &full_bytes[half_bytes..],
            }],
        )
        .expect("streaming chunk 1 fires");
    assert_eq!(c0[0].1, vec![[3, 1, 1]]);
    assert_eq!(c1[0].1, vec![[3, 1, 1]]);
    let mut streamed = c0[0].0.clone();
    streamed.extend_from_slice(&c1[0].0);

    // Also compute exact host reference for k=4, stride=2, pad_front=2, pad_back=0.
    let mut want = vec![0f32; 6 * CH_OUT];
    for to in 0..6usize {
        for oc in 0..CH_OUT {
            let mut acc = bias[oc];
            for it in 0..K_T {
                let ti = (to * STRIDE_T) as i64 - PAD_T as i64 + it as i64;
                if ti >= 0 && (ti as usize) < 12 {
                    for ic in 0..CH_IN {
                        let wk = (oc * CH_IN + ic) * K_T + it;
                        acc += full_x[ti as usize * CH_IN + ic] * w[wk];
                    }
                }
            }
            want[to * CH_OUT + oc] = bf16_round(acc);
        }
    }
    close("strided_causal_one_shot_vs_ref", &one_shot[0].0, &want);
    close("strided_causal_streamed_vs_one_shot", &streamed, &one_shot[0].0);

    drop(shell);
    let _ = std::fs::remove_dir_all(&dir);
}
