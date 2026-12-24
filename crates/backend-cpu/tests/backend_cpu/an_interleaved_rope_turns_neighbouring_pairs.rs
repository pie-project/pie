//! `elemwise.rope` turned `rotary.full(interleaved = True)` on the host: pair
//! `i` of a head is elements `(2i, 2i + 1)`, turned at position
//! `p * theta^(-2i / head_dim)`, in q and k alike (`torch.view_as_complex`
//! over neighbouring pairs, as `precompute_freqs_cis` rotary embeddings
//! read them).

use backend_cpu::Forward;
use backend_cpu::forward::Values;
use poem::star::{Knobs, Program, Source};
use poem_ir::Platform;

const HEAD: usize = 8;
const THETA: f32 = 100.0;

const PROGRAM: &str = r#"
def forward(s, inputs):
    x = s.embed(inputs.tokens())
    q, k = ops.elemwise.rope(x, inputs.positions(), 8, 100.0, rotary.full(interleaved = True), k = x * 2.0)
    output("q", q)
    output("k", k)

def model():
    return program(struct(embed = embed(4, 16, dtype.f32)), forward)
"#;

#[test]
fn an_interleaved_rope_turns_neighbouring_pairs() {
    let source = Source::files([("turn.poem", PROGRAM)]).unwrap();
    let trace = Program::open(&source, "turn.poem")
        .and_then(|p| p.trace("turn", Platform::Cuda, &Knobs::default()))
        .unwrap_or_else(|e| panic!("{e:#}"));
    let table: Vec<f32> = (0..4 * 16).map(|i| (i as f32 * 0.37).sin()).collect();
    let planes = table.clone();
    let mut fwd = Forward::new(trace.clone(), None, &|_: &str, _: usize| planes.clone())
        .expect("the host forward builds");
    let tokens = [2u32, 0, 3];
    let word = trace
        .facts
        .word(&poem_ir::Request::new(tokens.len() as u32, false));
    let outs = fwd.step(&tokens, 5, word).expect("the step runs");
    for (name, scale) in [("q", 1.0f32), ("k", 2.0)] {
        let Values::F32(got) = &outs.iter().find(|o| o.name == name).expect(name).values else {
            panic!("a float output");
        };
        for (t, &token) in tokens.iter().enumerate() {
            let x: Vec<f32> = table[token as usize * 16..][..16]
                .iter()
                .map(|v| v * scale)
                .collect();
            let p = (5 + t) as f32;
            for c in 0..16 {
                let i = (c % HEAD) / 2;
                let (sin, cos) = (p * THETA.powf(-2.0 * i as f32 / HEAD as f32)).sin_cos();
                let want = if c % 2 == 0 {
                    x[c] * cos - x[c + 1] * sin
                } else {
                    x[c] * cos + x[c - 1] * sin
                };
                let g = got[t * 16 + c];
                assert!(
                    (g - want).abs() < 1e-5,
                    "{name} row {t} column {c}: {g}, want {want}"
                );
            }
        }
    }
}
