//! A program states the dtype its release computes in (`program(...,
//! compute = dtype.f16)`), and a deployment's target still chooses
//! what its weights are stored as. With no target, a weight stating no
//! dtype is held at the program's compute dtype; with one, at the target's.
//! An engine whose f16 products read f16 weights only refuses at load,
//! naming the weight, a product computing in f16 over weights stored
//! otherwise, and loads the one it has a kernel for.

use poem::star::{Knobs, Program, Source};
use poem_ir::{Dtype, Platform};

fn trace(weights: Option<Dtype>) -> poem_ir::Trace {
    let entry = r#"
def forward(s, inputs):
    x = inputs.input("x", "row", 16, dtype.f32).cast(dtype.f16)
    output("y", s.proj(x).cast(dtype.f32))

def model():
    return program(struct(proj = linear(16, 8, bias = True)), forward, compute = dtype.f16)
"#;
    let source = Source::files([("half.poem", entry.to_string())]).unwrap();
    let program = Program::open(&source, "half.poem").unwrap_or_else(|e| panic!("{e:#}"));
    let mut knobs = Knobs::default();
    if let Some(target) = weights {
        knobs.precisions = program.laid(target, &knobs).expect("a plain target");
    }
    program
        .trace("half", Platform::Cuda, &knobs)
        .unwrap_or_else(|e| panic!("{e:#}"))
}

fn stored(trace: &poem_ir::Trace, name: &str) -> Dtype {
    let param = trace.params.iter().find(|p| p.name == name);
    param
        .unwrap_or_else(|| panic!("`{name}` is a weight"))
        .dtype
}

#[test]
fn a_product_reads_its_weights_at_its_own_compute_dtype() {
    let plain = trace(None);
    assert_eq!(
        stored(&plain, "proj.w"),
        Dtype::F16,
        "held at the program's compute"
    );
    assert_eq!(stored(&plain, "proj.bias"), Dtype::F16, "its bias too");
    engine::load::refuse_unserved_products("cuda", &plain, engine::load::f16_reads_f16)
        .expect("f16 weights under f16 products load");

    let targeted = trace(Some(Dtype::Bf16));
    assert_eq!(
        stored(&targeted, "proj.w"),
        Dtype::Bf16,
        "held at the target"
    );
    let why =
        engine::load::refuse_unserved_products("cuda", &targeted, engine::load::f16_reads_f16)
            .expect_err("an f16 product over bf16 weights is refused")
            .to_string();
    assert!(
        why.contains("cuda")
            && why.contains("F16")
            && why.contains("Bf16")
            && why.contains("`proj.w`"),
        "the refusal names the engine, both dtypes and the weight: {why}"
    );
}
