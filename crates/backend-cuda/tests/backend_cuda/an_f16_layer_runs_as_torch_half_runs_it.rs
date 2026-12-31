#![cfg(feature = "device")]
//! A layer stated in f16 runs its products and its attention on f16 rows as
//! torch runs a half model: a product sums in f32 and lands rounded to f16
//! once (`cublasGemmEx` over `CUDA_R_16F` with `CUBLAS_COMPUTE_32F`), and an
//! attention scores and softmaxes in f32, takes the probabilities to f16 for
//! the value product, sums that in f32 and rounds each output once (the
//! flash kernel of `scaled_dot_product_attention` on `at::Half`).

use crate::common::{Lcg, Weights, f16};
use crate::common_dit::frame;
use crate::common_encoder::{self, Rig, WIDTH, attach, lane};

use backend_cuda::Graphs;
use engine::Engine;
use poem::{Dtype, Input, RaggedMask, Weight, ops};
use poem_ir::InputAxis;

/// Three lanes, 15 rows: one fire.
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

impl Half {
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
    let trace = crate::common::recorded(common_encoder::NAME, |inputs| {
        (Half { attend }).forward(inputs)
    });
    let weights = Weights::random(&trace, 29);
    let mut rig = Rig::load_trace(trace, &weights, 64, vec![16, 32, 64], Graphs::On);
    // Eighths in [-2, 2], which bf16 and f16 both hold exactly.
    let mut rng = Lcg::seeded(31);
    let inputs: Vec<Vec<f32>> = ROWS
        .iter()
        .map(|&n| {
            (0..n * WIDTH as usize)
                .map(|_| (rng.wide() * 16.0).round() / 8.0)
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
                f16(sum as f32)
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
                let sum: f32 = (0..rows).map(|j| f16(p[j]) * row(j, 2.0, 1.0)[d]).sum();
                out.push(f16(sum / mass));
            }
        }
        out
    };
    answers(true, attention, 2.0);
}
