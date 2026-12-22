#![cfg(feature = "device")]
//! A layer stated in f16 runs its products and its attention on f16 rows as
//! torch runs a half model: a product sums in f32 and lands rounded to f16
//! once (`cublasGemmEx` over `CUDA_R_16F` with `CUBLAS_COMPUTE_32F`), and an
//! attention scores and softmaxes in f32, takes the probabilities to f16 for
//! the value product, sums that in f32 and rounds each output once (the
//! flash kernel of `scaled_dot_product_attention` on `at::Half`).
//! And every other f16 arm (an embedding, a full rope interleaved and by
//! halves, gelu with and without tanh, silu, sums and products, a direct
//! and a depthwise convolution, a voxel attention) runs on the card as the
//! host runs it.

use crate::common_encoder::{self, Lcg, Rig, WIDTH, Weights, attach, frame, lane, to_f16};

use backend_cpu::Forward;
use backend_cpu::forward::{StreamLane, StreamStep, Values};
use backend_cuda::serve::{Clips, Seated};
use backend_cuda::{Boot, Graphs, Knobs, Recording, Shell};
use engine::Engine;
use poem::ops::conv::{self, ConvShape};
use poem::{Dtype, ForwardHybrid, Input, Platform, RaggedMask, StateRows, Weight, ops};
use poem_compiler::{Budget, VoxelLadder};
use poem_ir::{InputAxis, Turn};

/// Three lanes, 15 rows: one fire of the narrowest rung (16), which a load
/// that weighs no rates fires at.
const ROWS: [usize; 3] = [3, 5, 7];
const HEAD: u32 = 64;
const SM_SCALE: f32 = 0.125;

/// The latents taken to f16, then a product (`attend` false) or an
/// attention over each lane's rows (one head of [`HEAD`]: the latents
/// twice, scaled by powers of two, so each of q, k and v holds them
/// exactly); the first [`WIDTH`] columns land f32.
struct Half {
    attend: bool,
}

impl ForwardHybrid for Half {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let x = inputs.input("latents", Dtype::Bf16, InputAxis::Row, WIDTH, None);
        let x = ops::elemwise::cast(&x, Dtype::F16);
        let y = if self.attend {
            let twice = |a: f32, b: f32| {
                ops::gather::concat_cols(&[
                    &ops::elemwise::mul_scalar(a, &x),
                    &ops::elemwise::mul_scalar(b, &x),
                ])
            };
            let (q, k, v) = (twice(1.0, 1.0), twice(0.5, -0.25), twice(2.0, 1.0));
            let perm = inputs.row_permutation();
            let indptr = inputs.group_indptr();
            let o = ops::attn::ragged(
                &ops::gather::pack_rows(&q, &perm),
                &ops::gather::pack_rows(&k, &perm),
                &ops::gather::pack_rows(&v, &perm),
                &indptr,
                &indptr,
                HEAD,
                SM_SCALE,
                RaggedMask::GroupBlockDiagonal,
            )
            .unwrap();
            let o = ops::gather::unpack_rows(&o, &perm);
            ops::gather::split_cols(&o, &[WIDTH, HEAD - WIDTH]).remove(0)
        } else {
            let w = Weight::sym("w", [u64::from(WIDTH), u64::from(WIDTH)], Dtype::F16);
            ops::linear::matmul(&x, &w)
        };
        poem::output("hidden", &ops::elemwise::cast(&y, Dtype::F32), None);
    }
}

/// An f16 step at `x`: the distance from `x` to the next f16 out from zero.
fn ulp(x: f32) -> f32 {
    let a = x.abs().max(f32::from_bits(0x3880_0000)); // the least normal f16
    f32::from_bits(((a.to_bits() >> 23) - 10) << 23)
}

/// Each lane's rows on the device beside `want` of its latents, within
/// `ulps` f16 steps of each element.
fn answers(attend: bool, want: impl Fn(&Weights, &[f32], usize) -> Vec<f32>, ulps: f32) {
    let trace = poem::trace_hybrid(common_encoder::NAME, &Half { attend }, Platform::Cuda);
    let weights = Weights::random(&trace, 29);
    let mut rig = Rig::load_trace(trace, &weights, 64, vec![16, 32, 64], Graphs::On);
    // Eighths in [-2, 2], which bf16 and f16 both hold exactly.
    let mut rng = Lcg::seeded(31);
    let inputs: Vec<Vec<f32>> = ROWS
        .iter()
        .map(|&n| {
            (0..n * WIDTH as usize)
                .map(|_| (rng.unit() * 16.0).round() / 8.0)
                .collect()
        })
        .collect();
    let mut lanes = Vec::new();
    let mut attachments = Vec::new();
    for (at, (&n, x)) in ROWS.iter().zip(&inputs).enumerate() {
        let handles = rig.lane(n as u32);
        rig.publish(handles.instance, 0, x);
        let mut stated = lane(&rig, at as u32, &handles, at as u32);
        stated.kv_less = true;
        lanes.push(stated);
        attachments.push(attach(at as u32, &handles));
    }
    let mut ticket = rig
        .engine
        .submit(&frame(lanes, attachments))
        .expect("the frame fires");
    rig.engine
        .settle_frame(&mut ticket)
        .expect("the frame settles");
    for (at, (readout, (&n, x))) in ticket.steps[0]
        .readouts
        .iter()
        .zip(ROWS.iter().zip(&inputs))
        .enumerate()
    {
        let want = want(&weights, x, n);
        assert_eq!(readout.values.len(), want.len(), "lane {at}: length");
        for (i, (g, w)) in readout.values.iter().zip(&want).enumerate() {
            assert!(
                (g - w).abs() <= ulps * ulp(*w),
                "lane {at} element {i}: device {g}, torch's half {w}"
            );
        }
    }
}

/// Within one f16 step: the device sums the products in f32 in its own
/// order, which may land either side of a rounding boundary the f64 sum
/// lands one side of.
#[test]
fn an_f16_product_lands_its_f32_sum_rounded_to_f16() {
    if !crate::common::require_device() {
        return;
    }
    let product = |weights: &Weights, x: &[f32], rows: usize| {
        let (w, k) = (weights.get("w"), WIDTH as usize);
        (0..rows * k)
            .map(|e| {
                let (r, c) = (e / k, e % k);
                let sum: f64 = (0..k)
                    .map(|i| f64::from(x[r * k + i]) * f64::from(w[c * k + i]))
                    .sum();
                to_f16(sum as f32)
            })
            .collect()
    };
    answers(false, product, 1.0);
}

/// Within two f16 steps: the kernel takes its exponentials as `exp2` of
/// prescaled scores and sums in its own order, so a probability may round
/// to the f16 beside the reference's, moving an output by up to a step
/// besides the output's own rounding.
#[test]
fn an_f16_attention_softmaxes_in_f32_and_weighs_f16_probabilities() {
    if !crate::common::require_device() {
        return;
    }
    let attention = |_: &Weights, x: &[f32], rows: usize| {
        let k = WIDTH as usize;
        let row = |r: usize, a: f32, b: f32| -> Vec<f32> {
            let x = &x[r * k..(r + 1) * k];
            x.iter()
                .map(|v| v * a)
                .chain(x.iter().map(|v| v * b))
                .collect()
        };
        let mut out = Vec::with_capacity(rows * k);
        for i in 0..rows {
            let q = row(i, 1.0, 1.0);
            let scores: Vec<f32> = (0..rows)
                .map(|j| {
                    let key = row(j, 0.5, -0.25);
                    q.iter().zip(&key).map(|(a, b)| a * b).sum::<f32>() * SM_SCALE
                })
                .collect();
            let peak = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let p: Vec<f32> = scores.iter().map(|s| (s - peak).exp()).collect();
            let mass: f32 = p.iter().sum();
            for d in 0..k {
                let sum: f32 = (0..rows).map(|j| to_f16(p[j]) * row(j, 2.0, 1.0)[d]).sum();
                out.push(to_f16(sum / mass));
            }
        }
        out
    };
    answers(true, attention, 2.0);
}

const VOCAB: u32 = 16;
/// Two heads of [`HEAD`] the text rows turn, then the convolutions' channels.
const TEXT: u32 = 2 * HEAD;
const C: u32 = HEAD;
/// A token a voxel of one clip.
const CLIP: [u32; 3] = [8, 2, 1];

/// Every other f16 arm on one lane: its tokens embedded f16, turned by a
/// full rope interleaved and by halves, mixed through gelu (tanh and not),
/// silu, sums and products, laid over the clip; then a direct convolution
/// (an f16 bias added after it lands), a depthwise one (an f32 bias) and a
/// voxel attention over the clip. Both stages land side by side, f32.
struct Arms {
    table: Weight,
    conv_w: Weight,
    conv_b: Weight,
    dw_w: Weight,
    dw_b: Weight,
}

impl Arms {
    fn new() -> Arms {
        let taps = 3;
        Arms {
            table: Weight::sym("table", [u64::from(VOCAB), u64::from(TEXT)], Dtype::F16),
            conv_w: Weight::sym("conv.w", [u64::from(C), u64::from(TEXT * taps)], Dtype::F16)
                .conv_taps_major(TEXT, taps),
            conv_b: Weight::sym("conv.b", [u64::from(C)], Dtype::F16),
            dw_w: Weight::sym("dw.w", [u64::from(C), u64::from(taps)], Dtype::F16)
                .conv_taps_major(1, taps),
            dw_b: Weight::sym("dw.b", [u64::from(C)], Dtype::F32),
        }
    }

    fn weights(&self) -> [&Weight; 5] {
        [
            &self.table,
            &self.conv_w,
            &self.conv_b,
            &self.dw_w,
            &self.dw_b,
        ]
    }
}

impl ForwardHybrid for Arms {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        use ops::elemwise::{add, cast, gelu, mul, mul_scalar, rope, silu};
        let (grid, tgrid) = (inputs.grid(), inputs.token_grid([1, 1, 1]));
        let positions = inputs.positions();
        let t = ops::gather::embed(&inputs.tokens(), &self.table, VOCAB);
        // each turn on its own copies: a rope turns its rows in place
        let turn = |interleaved, q: f32, k: f32| {
            let (q, k) = rope(
                &mul_scalar(q, &t),
                &positions,
                HEAD,
                100.0,
                Turn::Full { interleaved },
                Some(&mul_scalar(k, &t)),
                None,
            );
            (q, k.expect("a turned k"))
        };
        let (qi, ki) = turn(true, 0.75, 0.5);
        let (qh, kh) = turn(false, 1.25, -2.0);
        let text = add(
            &mul(&gelu(&qi, true), &silu(&kh)),
            &add(&gelu(&ki, false), &qh),
        );
        let x = conv::unpatchify(&cast(&text, Dtype::F32), &tgrid, [1, 1, 1], &grid);
        let shape = ConvShape::conv3d([3, 1, 1], [1, 1, 1], [1, 0, 0]);
        let (h, g) = conv::conv3d(
            &cast(&x, Dtype::F16),
            &grid,
            &self.conv_w,
            Some(&self.conv_b),
            shape,
            None,
        );
        let (h, g) = conv::conv3d(
            &h,
            &g,
            &self.dw_w,
            Some(&self.dw_b),
            shape.depthwise(),
            None,
        );
        let o = ops::attn::voxel(&h, &mul_scalar(0.5, &h), &h, &g, SM_SCALE).unwrap();
        poem::output(
            "y",
            &ops::gather::concat_cols(&[&x, &cast(&o, Dtype::F32)]),
            Some(&g),
        );
    }
}

/// Each weight's values, f16 already where it is held f16, in its
/// checkpoint's order.
fn planes(name: &str, n: usize) -> Vec<f32> {
    let (seed, scale, round): (u64, f32, bool) = match name {
        "table" => (3, 1.5, true),
        "conv.w" => (5, 0.1, true),
        "conv.b" => (7, 0.5, true),
        "dw.w" => (11, 0.6, true),
        _ => (13, 0.25, false),
    };
    let mut rng = Lcg::seeded(seed);
    (0..n)
        .map(|_| {
            let v = rng.unit() * scale;
            if round { to_f16(v) } else { v }
        })
        .collect()
}

/// Within four f16 steps of the larger of the element and an eighth. The
/// card takes its exponentials and tanh by its own approximations and sums
/// a convolution's 384 products and an attention's weights in its own
/// order, so a value may land one f16 step beside the host's; a text column
/// lands four times in f16 after its turn (gelu, silu, their product, the
/// sums), each able to add a step, and a convolved one three (the direct
/// convolution with its bias, the depthwise, the attention). The rows near
/// zero are held to the step at an eighth.
#[test]
fn every_other_f16_arm_answers_what_the_host_answers() {
    let arms = Arms::new();
    let trace = poem::trace_hybrid("f16-arms", &arms, Platform::Cuda);
    let tokens: Vec<u32> = (0..CLIP.iter().product::<u32>())
        .map(|k| (k * 7 + 3) % VOCAB)
        .collect();
    let host = {
        let mut forward = Forward::new(trace.clone(), None, &planes).expect("the host builds");
        let outs = forward
            .stream(&StreamStep {
                lanes: vec![StreamLane {
                    word: 0,
                    rows: tokens.len(),
                    clip: Some(CLIP),
                }],
                inputs: Vec::new(),
                tokens: tokens.clone(),
            })
            .expect("the host step runs");
        match outs.into_iter().find(|o| o.name == "y").map(|o| o.values) {
            Some(Values::F32(v)) => v,
            other => panic!("the host reads out y: {other:?}"),
        }
    };

    if !crate::common::require_device() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("pie-f16-arms-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    let container = dir.join("arms.zt");
    let mut writer = ztensor::Writer::create(&container).expect("the container opens");
    // (a container holds its tensors in name order)
    let mut sorted = arms.weights();
    sorted.sort_by(|a, b| a.name.cmp(&b.name));
    for w in sorted {
        let n = w.shape.iter().product::<u64>() as usize;
        let values = planes(&w.name, n);
        let (leaf, bytes): (_, Vec<u8>) = if w.dtype == Dtype::F16 {
            let bytes = values
                .iter()
                .flat_map(|&v| half::f16::from_f32(v).to_bits().to_le_bytes());
            (ztensor::Leaf::F16, bytes.collect())
        } else {
            let bytes = values.iter().flat_map(|v| v.to_le_bytes());
            (ztensor::Leaf::F32, bytes.collect())
        };
        writer
            .add(&w.name, w.shape.clone(), leaf, &bytes)
            .expect("a weight");
    }
    writer.finish().expect("the container closes");
    let source = ztensor::Source::open(&container).expect("the container opens");
    let contract = {
        let mut b = poem::import::Builder::new(&source, 1, Platform::Cuda);
        for w in arms.weights() {
            b.read_own(w)
                .unwrap_or_else(|why| panic!("`{}`: {why}", w.name));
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
        ..crate::common::boot(trace, &contract, &container, Budget::new(4, 64), 64, 4)
    })
    .unwrap_or_else(|why| panic!("the card loads every f16 arm: {why}"));
    shell.open(0).expect("slot 0 opens");
    let lanes = [Seated::of(backend_cuda::Lane {
        slot: 0,
        word: 0,
        tokens: &tokens,
    })];
    let clips = [CLIP];
    let fired = [Clips {
        lane: 0,
        clips: &clips,
        payload: &[],
        input: 0,
    }];
    let card = shell
        .fire_voxels(&lanes, &fired)
        .expect("the card fires")
        .remove(0)
        .0;
    drop(shell);
    let _ = std::fs::remove_dir_all(&dir);

    assert_eq!(card.len(), host.len(), "a row a voxel, both stages");
    let width = (TEXT + C) as usize;
    let mut worst = [0f32; 2];
    for (i, (g, w)) in card.iter().zip(&host).enumerate() {
        let stage = usize::from(i % width >= TEXT as usize);
        let steps = (g - w).abs() / ulp(w.abs().max(0.125));
        worst[stage] = worst[stage].max(steps);
        assert!(
            steps <= 4.0,
            "voxel {} column {}: card {g}, host {w}",
            i / width,
            i % width
        );
    }
    eprintln!(
        "f16 steps apart, worst: text {:.1}, convolved {:.1}",
        worst[0], worst[1]
    );
    assert!(
        host.iter().filter(|v| v.abs() > 0.05).count() * 2 > host.len(),
        "the rows are mostly live, not a readout of zeros"
    );
}
