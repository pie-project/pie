//! An engine with no f16 kernels refuses a program that computes in f16 at
//! load, naming the first op that lands f16 rows, and loads the same
//! program computing in bf16.

use poem::star::{Knobs, Program, Source};
use poem_ir::Platform;

fn trace(dt: &str) -> poem_ir::Trace {
    let entry = format!(
        r#"
def forward(s, inputs):
    x = inputs.input("x", dtype.f32, "row", 16).cast(dtype.{dt})
    output("y", s.proj(x).cast(dtype.f32))

def model():
    return program(struct(proj = linear(16, 8, dtype.{dt})), forward)
"#
    );
    let source = Source::files([("half.poem", entry)]).unwrap();
    Program::open(&source, "half.poem")
        .and_then(|p| p.trace("half", Platform::Cuda, &Knobs::default()))
        .unwrap_or_else(|e| panic!("{e:#}"))
}

#[test]
fn an_engine_without_f16_kernels_refuses_f16_compute() {
    let refused = engine::load::refuse_f16_compute("vulkan", &trace("f16"))
        .expect_err("an f16 program is refused");
    let why = refused.to_string();
    assert!(
        why.contains("the vulkan engine") && why.contains("`elemwise.cast`"),
        "the refusal names the engine and the op: {why}"
    );
    engine::load::refuse_f16_compute("vulkan", &trace("bf16")).expect("a bf16 program loads");
}
