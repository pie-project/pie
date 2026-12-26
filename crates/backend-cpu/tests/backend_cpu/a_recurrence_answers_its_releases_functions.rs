//! The recurrent mixers answer the functions their releases run (`transformers`: Qwen3-Next's
//! `l2norm` and recurrent gated delta rule, Nemotron-H's selective state update and gated norm;
//! torch's `conv1d` under SiLU): five rows, the last two in a fire of their own that takes the
//! state on. Every input and weight is `drawn` alike there.

use backend_cpu::Forward;
use backend_cpu::forward::{Fire, StreamLane, StreamStep, Values};
use poem::ops::ssm;
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, Weight};
use poem_ir::InputAxis;

const ROWS: usize = 5;

struct Mixers;

impl ForwardHybrid for Mixers {
    fn states(&self) -> StateRows {
        let mut rows = StateRows::new();
        rows.state("conv", [4, 3], Dtype::F32);
        rows.state("delta", [2, 4, 3], Dtype::F32);
        rows.state("scan", [4, 2, 3], Dtype::F32);
        rows
    }

    fn forward(&self, inputs: Input) {
        let row = |name: &str, width| inputs.input(name, Dtype::F32, InputAxis::Row, width, None);
        let w = |name: &str, dims: &[u64]| Weight::sym(name, dims.to_vec(), Dtype::F32);
        let (taps, bias) = (w("w2", &[3, 3]), w("w3", &[3]));
        let conv = inputs.state("conv");
        let y = ssm::causal_conv1d_dilated(&row("x1", 3), &taps, Some(&bias), conv, 3, 2);
        poem::output("conv", &y, None);
        let (qkv, gates) = (row("x4", 14), row("x5", 4));
        let y = ssm::gated_delta(&qkv, &qkv, &gates, inputs.state("delta"), 1, 2, 4, 3);
        poem::output("delta", &y, None);
        let [a_log, dt_bias, d] = ["w9", "w10", "w11"].map(|name| w(name, &[4]));
        let y = ssm::mamba2(
            &row("x6", 20),
            &row("x7", 4),
            &row("x8", 8),
            &a_log,
            &dt_bias,
            &d,
            &w("w12", &[8]),
            1e-5,
            inputs.state("scan"),
            4,
            2,
            3,
        );
        poem::output("scan", &y, None);
    }
}

/// `n` numbers of the seed `name` ends in.
fn drawn(name: &str, n: usize) -> Vec<f32> {
    let seed: usize = name[1..].parse().expect("a seed");
    (0..n)
        .map(|i| ((i * 37 + seed * 11) % 64) as f32 / 32.0 - 1.0)
        .collect()
}

#[test]
fn a_recurrence_answers_its_releases_functions() {
    let trace = poem::trace_hybrid("mixers", &Mixers, Platform::Cuda);
    let mut forward = (Forward::new(trace.clone(), None, &drawn))
        .expect("the forward builds")
        .exact();
    let word = trace.facts.word(&poem_ir::Request::new(ROWS as u32, false));
    let mut got = [vec![], vec![], vec![]];
    for (from, to) in [(0, 3), (3, ROWS)] {
        let of = |(name, width): (&'static str, usize)| {
            let rows = &drawn(name, ROWS * width)[from * width..to * width];
            (name, rows.to_vec())
        };
        let widths = [
            ("x1", 3),
            ("x4", 14),
            ("x5", 4),
            ("x6", 20),
            ("x7", 4),
            ("x8", 8),
        ];
        let positions: Vec<i32> = (from as i32..to as i32).collect();
        let step = StreamStep {
            lanes: vec![StreamLane {
                word,
                rows: to - from,
                clip: None,
            }],
            inputs: widths.map(of).to_vec(),
            tokens: vec![0; to - from],
        };
        let fire = Fire {
            positions: Some(&positions),
            readout: None,
            groups: None,
            seats: None,
            media: &[],
        };
        let outs = forward.stream_fire(&step, &fire).expect("the fire runs");
        for (got, out) in got.iter_mut().zip(&outs) {
            match &out.values {
                Values::F32(v) => got.extend_from_slice(v),
                Values::I32(_) => panic!("`{}` is f32", out.name),
            }
        }
    }
    let conv = [
        0.015869, -0.273694, 0.010858, 0.015869, -0.247448, -0.182554, -0.194500, -0.147109,
        0.708501, 0.481617, -0.278396, 0.382509, 0.291873, -0.268243, -0.172489,
    ];
    let delta = [
        -0.148835, 0.310072, -0.024806, 0.069616, -0.019204, 0.045611, -0.126795, 0.338231,
        -0.001112, 0.254665, -0.142702, 0.147268, -0.001180, 0.006923, -0.001082, -0.000091,
        0.002329, 0.000563, -0.054055, 0.168863, -0.090049, 0.014944, -0.016871, 0.006346,
        0.099091, -0.357775, 0.040531, -0.066361, -0.045203, -0.063775,
    ];
    let scan = [
        -0.594265, 0.262828, -0.139830, 0.955171, -0.207179, 1.646189, 0.000000, 0.078111,
        -0.407028, -0.018647, -0.767385, 0.820868, -0.335767, -0.189320, 0.001451, 1.145347,
        -0.174136, 0.105283, -1.018776, 0.433948, -0.387551, 0.257541, 0.071156, -0.360557,
        -0.329868, 0.149153, -0.152479, 1.111162, -0.216568, 1.424803, 0.051642, -0.235353,
        0.404505, -0.036250, 1.08619, -0.111440, -0.098367, 1.48845, 0.017808, -0.806550,
    ];
    let wants: [(&str, &[f32]); 3] = [("conv", &conv), ("delta", &delta), ("scan", &scan)];
    for ((name, want), got) in wants.iter().zip(&got) {
        let off = (want.iter().zip(got)).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(
            want.len() == got.len() && off < 2e-6,
            "{name}: off by {off}"
        );
    }
}
