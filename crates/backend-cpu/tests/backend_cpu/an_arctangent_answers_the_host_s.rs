//! `x.atan()` (`UnaryOp::Atan`) runs on the host forward as the host's
//! arctangent: what a diffusion schedule reads its timesteps through
//! (`t = atan(sigma) * 2 / pi`).

use backend_cpu::Forward;
use backend_cpu::forward::{StreamLane, StreamStep, Values};
use poem::star::Package;
use poem_ir::{Dtype, Platform};

const WIDTH: usize = 8;

const PROGRAM: &str = r#"
SPECS = [spec("atan", template = template("raw"), tokenizer = tokenizer())]

def model(c, deploy):
    def forward(s, inputs):
        x = inputs.input("x", dtype.f32, "row", 8)
        output("y", x.atan())

    return module(struct(), forward)
"#;

#[test]
fn an_arctangent_answers_the_host_s() {
    let pkg = Package::new("atan", &[("atan.poem", PROGRAM)]).expect("the package loads");
    let deploy = poem_compiler::catalog::one_rank(Dtype::Bf16, Dtype::Bf16);
    let trace = pkg
        .trace("atan", &deploy, "atan", Platform::Cuda)
        .expect("the program traces");
    let rows = 3usize;
    let x: Vec<f32> = (0..rows * WIDTH)
        .map(|i| (i as f32 - 12.0) * 0.75 * if i % 5 == 0 { 400.0 } else { 1.0 })
        .collect();
    let mut fwd = Forward::new(trace.clone(), None, &|_: &str, _: usize| Vec::new())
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
    let out = outs.iter().find(|o| o.name == "y").expect("a y output");
    let Values::F32(got) = &out.values else {
        panic!("float output");
    };
    assert_eq!(got.len(), x.len());
    for (&g, &v) in got.iter().zip(&x) {
        assert_eq!(g, v.atan(), "atan({v})");
    }
}
