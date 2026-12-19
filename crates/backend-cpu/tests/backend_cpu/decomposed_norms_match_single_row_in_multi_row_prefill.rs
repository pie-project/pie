//! Every pure-math normalization helper in `models/lib/norm.poem` must answer
//! identically for each row of a multi-row prefill (`rows = 70`) as for a
//! single-row decode (`rows = 1`), with zero cross-row or wrong-axis reduction.

use backend_cpu::Forward;
use backend_cpu::forward::{StreamLane, StreamStep, Values};
use poem::star::{Knobs, Program, Source};
use poem_ir::Platform;

const NORM_PROGRAM: &str = r#"
load("./lib/norm.poem", "layernorm", "layernorm_no_scale", "rmsnorm", "rmsnorm_no_scale", "rmsnorm_per_head", "rmsnorm_plus_one", "standardize")

s = struct(
    w_row = weight([64]),
    w_head = weight([16]),
    w_bias = weight([64]),
    w_scale = weight([64]),
)

def forward(w, inputs):
    x = inputs.input("x", dtype.bf16, "row", 64)
    a = rmsnorm(x, w.w_row, 1e-6)
    b = rmsnorm_plus_one(a, w.w_row, 1e-6)
    c = rmsnorm_per_head(b, w.w_head, 16, 1e-6)
    d = rmsnorm_no_scale(c, 16, 1e-6)
    e = layernorm(d, w.w_row, w.w_bias, 1e-6)
    f = layernorm_no_scale(e, 1e-6)
    g = standardize(f, w.w_bias, w.w_scale)
    output("y", g)

def model():
    return program(s, forward)
"#;

#[test]
fn norm_poem_multi_row_prefill_matches_single_row_decode() {
    let norm_lib = include_str!("../../../../models/lib/norm.poem");
    let source = Source::files([
        ("norm_parity.poem", NORM_PROGRAM),
        ("lib/norm.poem", norm_lib),
    ])
    .unwrap();
    let trace = Program::open(&source, "norm_parity.poem")
        .and_then(|p| p.trace("norm-parity", Platform::Metal, &Knobs::default()))
        .unwrap_or_else(|e| panic!("{e:#}"));

    let plane = |name: &str, len: usize| -> Vec<f32> {
        let seed: u32 = name
            .bytes()
            .fold(17u32, |a, b| a.wrapping_mul(31).wrapping_add(u32::from(b)));
        (0..len)
            .map(|i| {
                let x = seed.wrapping_add((i as u32).wrapping_mul(2_654_435_761));
                let unit = ((x >> 16) as f32) / 65535.0;
                (unit - 0.5) * 2.0 + 1.0
            })
            .collect()
    };

    let mut fwd = Forward::new(trace.clone(), None, &plane).expect("host forward builds");
    let rows = 70usize;
    let width = 64usize;
    let x_all: Vec<f32> = (0..rows * width)
        .map(|i| {
            let v = ((i as u32).wrapping_mul(1_103_515_245).wrapping_add(12_345) >> 16) as f32;
            (v / 65535.0 - 0.5) * 4.0
        })
        .collect();

    let word_multi = trace.facts.word(&poem_ir::Request::new(rows as u32, false));
    let multi_outs = fwd
        .stream(&StreamStep {
            lanes: vec![StreamLane {
                word: word_multi,
                rows,
                clip: None,
            }],
            inputs: vec![("x", x_all.clone())],
            tokens: vec![],
        })
        .expect("multi-row stream runs");
    let Values::F32(multi_y) = &multi_outs[0].values else {
        panic!("expected float output");
    };
    assert_eq!(multi_y.len(), rows * width);

    let word_single = trace.facts.word(&poem_ir::Request::new(1, false));
    for r in 0..rows {
        let single_outs = fwd
            .stream(&StreamStep {
                lanes: vec![StreamLane {
                    word: word_single,
                    rows: 1,
                    clip: None,
                }],
                inputs: vec![("x", x_all[r * width..(r + 1) * width].to_vec())],
                tokens: vec![],
            })
            .expect("single-row stream runs");
        let Values::F32(single_y) = &single_outs[0].values else {
            panic!("expected float output");
        };
        assert_eq!(
            &multi_y[r * width..(r + 1) * width],
            single_y.as_slice(),
            "row {r} of {rows}-row prefill must match 1-row decode bit-for-bit"
        );
    }
}
