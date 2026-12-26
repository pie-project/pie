//! A ragged attention's relative bias times a gate a row states a head
//! (`RaggedMask::RelativeBias`'s `gate`): two lanes, each key's distance
//! counted within its own, answer the direct computation.

use crate::common::bf16;
use backend_cpu::Forward;
use backend_cpu::forward::{StreamLane, StreamStep, Values};
use poem::ops::{attn, elemwise, gather};
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, Weight};
use poem_compiler::testing;
use poem_ir::InputAxis;

const HEADS: usize = 2;
const D: usize = 4;
const C: usize = HEADS * D;
/// Distances past 2 read the table's last column.
const MAX_LEN: usize = 3;
const BUCKETS: usize = 8;
const LANES: [usize; 2] = [5, 3];

struct Gated;

impl ForwardHybrid for Gated {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let x = inputs.input("x", Dtype::Bf16, InputAxis::Row, C as u32, None);
        let gate = inputs.input("gate", Dtype::F32, InputAxis::Row, HEADS as u32, None);
        let perm = inputs.row_permutation();
        let (x, gate) = (
            gather::pack_rows(&x, &perm),
            gather::pack_rows(&gate, &perm),
        );
        let table = elemwise::relative_bucket_bias(
            inputs.recorder(),
            &Weight::sym("bias", [BUCKETS as u64, HEADS as u64], Dtype::F32),
            MAX_LEN as u32,
            BUCKETS as u32,
            16.0,
            true,
        );
        let at = inputs.lane_indptr();
        let mask = attn::relative_bias(&table, MAX_LEN as u32, Some(&gate)).unwrap();
        let o = attn::ragged(&x, &x, &x, &at, &at, D as u32, 0.5, mask).unwrap();
        poem::output("y", &gather::unpack_rows(&o, &perm), None);
    }
}

fn drawn(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            bf16(((s >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 2.0)
        })
        .collect()
}

#[test]
fn a_gate_scales_a_rows_relative_bias() {
    let rows: usize = LANES.iter().sum();
    let (x, gate, bias) = (
        drawn(7, rows * C),
        drawn(8, rows * HEADS),
        drawn(9, BUCKETS * HEADS),
    );
    let trace = poem::trace_hybrid("gated", &Gated, Platform::Cuda);
    let mut forward =
        Forward::new(trace, None, &|_: &str, _: usize| bias.clone()).expect("its weight loads");
    let step = StreamStep {
        lanes: (LANES.iter())
            .map(|&rows| StreamLane {
                word: 0,
                rows,
                clip: None,
            })
            .collect(),
        inputs: vec![("x", x.clone()), ("gate", gate.clone())],
        tokens: Vec::new(),
    };
    let outs = forward.stream(&step).expect("the step runs");
    let y = outs.iter().find(|o| o.name == "y").expect("it reads out y");
    let Values::F32(got) = &y.values else {
        panic!("a float output")
    };

    let mut want = Vec::new();
    for (lane, &n) in LANES.iter().enumerate() {
        let base: usize = LANES[..lane].iter().sum();
        for q in 0..n {
            for h in 0..HEADS {
                let of = |r: usize| &x[(base + r) * C + h * D..][..D];
                let scores: Vec<f32> = (0..n)
                    .map(|k| {
                        // A key ahead reads the upper half's buckets.
                        let bucket = q.abs_diff(k).min(MAX_LEN - 1) + usize::from(k > q) * 4;
                        let dot: f32 = of(q).iter().zip(of(k)).map(|(a, b)| a * b).sum();
                        dot * 0.5 + bias[bucket * HEADS + h] * gate[(base + q) * HEADS + h]
                    })
                    .collect();
                let e: Vec<f32> = scores.iter().map(|s| s.exp()).collect();
                let sum: f32 = e.iter().sum();
                for c in 0..D {
                    want.push((0..n).map(|k| e[k] / sum * of(k)[c]).sum::<f32>());
                }
            }
        }
    }
    let worst = testing::worst(got, &want);
    // (bf16 rows: the attention's output rounds)
    assert!(worst < 1e-2, "max |delta| {worst}");
}
