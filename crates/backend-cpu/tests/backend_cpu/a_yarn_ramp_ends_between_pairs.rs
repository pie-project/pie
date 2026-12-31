//! `rotary.yarn` of a release that states `truncate: false` (gpt-oss) on the
//! host: its ramp runs between the pairs as they come out, not the whole ones
//! about them, so the pairs under it turn at the release's frequencies.

use backend_cpu::Forward;
use backend_cpu::forward::Values;
use poem::star::{Knobs, Program, Source};
use poem_ir::Platform;

const HEAD: usize = 64;

const PROGRAM: &str = r#"
def forward(s, inputs):
    x = s.embed(inputs.tokens())
    scaling = yarn(factor = 32.0, beta_fast = 32.0, beta_slow = 1.0, original_max_position = 4096, truncate = False)
    q, k = ops.elemwise.rope(x, inputs.positions(), 64, 150000.0, rotary.yarn(scaling, attention_factor = 1.0), k = x * 1.0)
    output("q", q)

def model():
    return program(struct(embed = embed(4, 64, dtype.f32)), forward)
"#;

#[test]
fn a_yarn_ramp_ends_between_pairs() {
    let source = Source::files([("turn.poem", PROGRAM)]).unwrap();
    let trace = Program::open(&source, "turn.poem")
        .and_then(|p| p.trace("turn", Platform::Cuda, &Knobs::default()))
        .unwrap_or_else(|e| panic!("{e:#}"));
    // (each pair is (1, 0): it turns to its angle's cos and sin)
    let table: Vec<f32> = (0..4 * HEAD)
        .map(|i| f32::from(i % HEAD < HEAD / 2))
        .collect();
    let mut fwd = Forward::new(trace.clone(), None, &|_: &str, _: usize| table.clone())
        .expect("the host forward builds");
    let word = trace.facts.word(&poem_ir::Request::new(1, false));
    let position = 40;
    let outs = fwd.step(&[1], position, word).expect("the step runs");
    let Values::F32(got) = &outs[0].values else {
        panic!("a float output");
    };
    let (low, high) = (8.092_779_115_5_f64, 17.398_024_501_6);
    for i in 0..HEAD / 2 {
        let past = ((i as f64 - low) / (high - low)).clamp(0.0, 1.0);
        let turn = 150_000f64.powf(-2.0 * i as f64 / HEAD as f64) * (past / 32.0 + 1.0 - past);
        let (sin, cos) = (position as f64 * turn).sin_cos();
        let (c, s) = (f64::from(got[i]), f64::from(got[i + HEAD / 2]));
        assert!(
            (c - cos).abs() < 1e-4 && (s - sin).abs() < 1e-4,
            "pair {i}: ({c}, {s}), want ({cos}, {sin})"
        );
    }
}
