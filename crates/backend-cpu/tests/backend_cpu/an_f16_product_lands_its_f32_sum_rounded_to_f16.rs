//! A program that computes in f16 (its weight and activation stated
//! `dtype.f16`) runs on the host as torch's half product does: the operands
//! held at f16, their products summed wider, the sum rounded once to f16
//! (torch's fp16 matmul accumulates in f32 by default, `CUBLAS_COMPUTE_32F`;
//! its docs' "Reduced Precision Reduction in FP16 GEMMs"). A bf16 rounding
//! of any of the three would miss the f16 answer by more than its rounding.

use backend_cpu::Forward;
use backend_cpu::forward::{StreamLane, StreamStep, Values};
use poem::star::{Knobs, Program, Source};
use poem_ir::Platform;
use poem_loop::skeleton::round_f16;

const K: usize = 16;
const N: usize = 8;

const PROGRAM: &str = r#"
def forward(s, inputs):
    x = inputs.input("x", dtype.f32, "row", 16).cast(dtype.f16)
    output("y", s.proj(x).cast(dtype.f32))

def model():
    return program(struct(proj = linear(16, 8, dtype.f16)), forward)
"#;

#[test]
fn an_f16_product_lands_its_f32_sum_rounded_to_f16() {
    let source = Source::files([("half.poem", PROGRAM)]).unwrap();
    let trace = Program::open(&source, "half.poem")
        .and_then(|p| p.trace("half", Platform::Cuda, &Knobs::default()))
        .unwrap_or_else(|e| panic!("{e:#}"));
    let rows = 3usize;
    // Neither the weight nor the activation is held exactly at f16 or bf16.
    let w: Vec<f32> = (0..N * K).map(|i| (i as f32 * 0.137).sin() * 0.3).collect();
    let x: Vec<f32> = (0..rows * K)
        .map(|i| (i as f32 * 0.291).cos() * 1.7)
        .collect();
    let planes = w.clone();
    let mut fwd = Forward::new(trace.clone(), None, &|_: &str, _: usize| planes.clone())
        .expect("the host forward builds");
    let outs = fwd
        .stream(&StreamStep {
            lanes: vec![StreamLane {
                word: trace.facts.word(&poem_ir::Request::new(rows as u32, false)),
                rows,
                clip: None,
            }],
            inputs: vec![("x", x.clone())],
            tokens: vec![],
        })
        .expect("the fire runs");
    let Values::F32(got) = &outs.iter().find(|o| o.name == "y").expect("y").values else {
        panic!("float output");
    };
    for r in 0..rows {
        for n in 0..N {
            let sum: f64 = (0..K)
                .map(|k| f64::from(round_f16(x[r * K + k])) * f64::from(round_f16(w[n * K + k])))
                .sum();
            let want = round_f16(sum as f32);
            assert_eq!(got[r * N + n], want, "row {r}, column {n}");
        }
    }
}
