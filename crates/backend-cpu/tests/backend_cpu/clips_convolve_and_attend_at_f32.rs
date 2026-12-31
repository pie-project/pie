//! The ops over a clip's rows at f32, on the host: a convolution and each
//! attention (over the clip, over channels, by relative positions) answer
//! their formula to f32's own precision, which no bf16 row on the way keeps.

use backend_cpu::Forward;
use backend_cpu::forward::{StreamLane, StreamStep, Values};
use poem::ops::conv::{self, ConvShape};
use poem::ops::{attn, gather};
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, Weight};
use poem_ir::InputAxis;

/// Two heads, or groups, of two channels.
const C: usize = 4;
const D: usize = 2;
const N: usize = 5;
const SCALE: f32 = 0.7;

struct Clips;

impl ForwardHybrid for Clips {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let g = inputs.grid();
        let x = inputs.input("x", Dtype::F32, InputAxis::Voxel, 3 * C as u32, None);
        let (q, k, v) = gather::split_qkv(&x, C as u32, C as u32);
        let weight =
            |name, shape: [usize; 2]| Weight::sym(name, shape.map(|n| n as u64), Dtype::F32);
        let shape = ConvShape::conv3d([3, 1, 1], [1, 1, 1], [1, 0, 0]).depthwise();
        let taps = weight("taps", [C, 3]).conv_taps_major(1, 3);
        let (y, to) = conv::conv3d(&q, &g, &taps, None, shape, None);
        poem::output("conv3d", &y, Some(&to));
        let o = attn::voxel(&q, &k, &v, &g, SCALE).expect("over the clip");
        poem::output("voxel", &o, Some(&g));
        let o = attn::channel(&q, &k, &v, &g, D as u32).expect("over channels");
        poem::output("channel", &o, Some(&g));
        let (rel, bias_u, bias_v) = (
            weight("rel", [C, C]),
            weight("bias_u", [C / D, D]),
            weight("bias_v", [C / D, D]),
        );
        let o = attn::rel_pos(
            &q, &k, &v, &g, &rel, &bias_u, &bias_v, SCALE, None, None, None,
        )
        .expect("by relative positions");
        poem::output("rel_pos", &o, Some(&g));
    }
}

/// `n` numbers bf16 holds none of, their own for each `seed`.
fn some(seed: f32, n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (seed + i as f32 * 1.37).sin() * 1.1)
        .collect()
}

/// `values` weighed by the softmax of `scores`.
fn attended(scores: &[f64], values: impl Iterator<Item = f64>) -> f64 {
    let weights: Vec<f64> = scores.iter().map(|s| s.exp()).collect();
    let sum: f64 = weights.iter().zip(values).map(|(w, v)| w * v).sum();
    sum / weights.iter().sum::<f64>()
}

#[test]
fn clips_convolve_and_attend_at_f32() {
    let planes = |name: &str, _: usize| match name {
        "taps" => some(1.0, C * 3),
        "rel" => some(2.0, C * C),
        "bias_u" => some(3.0, C),
        "bias_v" => some(4.0, C),
        other => panic!("no weight `{other}`"),
    };
    let x = some(5.0, N * 3 * C);
    let trace = poem::trace_hybrid("clips", &Clips, Platform::Cuda);
    let outs = Forward::new(trace, None, &planes)
        .expect("the weights load")
        .stream(&StreamStep {
            lanes: vec![StreamLane {
                word: 0,
                rows: N,
                clip: Some([N as u32, 1, 1]),
            }],
            inputs: vec![("x", x.clone())],
            tokens: Vec::new(),
        })
        .expect("the step runs");

    let held = |name: &str| -> Vec<f64> { planes(name, 0).into_iter().map(f64::from).collect() };
    let (taps, rel, bias_u, bias_v) = (held("taps"), held("rel"), held("bias_u"), held("bias_v"));
    let at = |part: usize, r: usize, c: usize| f64::from(x[(r * 3 + part) * C + c]);
    let (q, k, v) = (|r, c| at(0, r, c), |r, c| at(1, r, c), |r, c| at(2, r, c));
    let scale = f64::from(SCALE);
    // column `c` of the projected sinusoid of a distance
    let place = |far: f64, c: usize| -> f64 {
        (0..C)
            .map(|m| {
                let turn = far / 10_000f64.powf((m / 2 * 2) as f64 / C as f64);
                rel[c * C + m] * if m % 2 == 0 { turn.sin() } else { turn.cos() }
            })
            .sum()
    };
    let want = |op: &str, r: usize, c: usize| -> f64 {
        let group = c / D * D..(c / D + 1) * D;
        match op {
            "conv3d" => (0..3)
                .filter_map(|tap| Some((tap, (r + tap).checked_sub(1).filter(|&s| s < N)?)))
                .map(|(tap, s)| q(s, c) * taps[c * 3 + tap])
                .sum(),
            "voxel" => {
                let score = |j| (0..C).map(|c| q(r, c) * k(j, c)).sum::<f64>() * scale;
                attended(
                    &(0..N).map(score).collect::<Vec<_>>(),
                    (0..N).map(|j| v(j, c)),
                )
            }
            "channel" => {
                let score = |j| (0..N).map(|r| q(r, c) * k(r, j)).sum::<f64>() / (N as f64).sqrt();
                attended(
                    &group.clone().map(score).collect::<Vec<_>>(),
                    group.map(|j| v(r, j)),
                )
            }
            _ => {
                let score = |j: usize| {
                    let of = |c| {
                        (q(r, c) + bias_u[c]) * k(j, c)
                            + (q(r, c) + bias_v[c]) * place(r as f64 - j as f64, c)
                    };
                    group.clone().map(of).sum::<f64>() * scale
                };
                attended(
                    &(0..N).map(score).collect::<Vec<_>>(),
                    (0..N).map(|j| v(j, c)),
                )
            }
        }
    };
    for op in ["conv3d", "voxel", "channel", "rel_pos"] {
        let Values::F32(got) = &outs
            .iter()
            .find(|o| o.name == op)
            .expect("it is read")
            .values
        else {
            panic!("`{op}` lands floats");
        };
        assert_eq!(got.len(), N * C);
        for (i, &got) in got.iter().enumerate() {
            let want = want(op, i / C, i % C);
            assert!(
                (f64::from(got) - want).abs() < 2e-6,
                "{op} {i}: {got}, not {want}"
            );
        }
    }
}
