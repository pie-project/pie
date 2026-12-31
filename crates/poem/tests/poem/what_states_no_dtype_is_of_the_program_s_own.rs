//! What a program states no dtype of, a weight, an input, a slab or a cast,
//! is of the one it computes in, whichever a deployment asks.

use poem::star::{Knobs, Program, Source};
use poem::{Dtype, Platform};

const ENTRY: &str = r#"
def forward(s, inputs):
    x = inputs.input("x", "row", 8)
    y = (x.cast(dtype.f32) * s.w.cast(dtype.f32)).cast()
    output("y", y + s.w.cast())

def model():
    return program(struct(w = weight([8])), forward)
"#;

#[test]
fn what_states_no_dtype_is_of_the_program_s_own() {
    let program = Program::open(&Source::files([("m.poem", ENTRY)]).unwrap(), "m.poem")
        .unwrap_or_else(|e| panic!("{e:#}"));
    let all_of = |compute| {
        let knobs = Knobs {
            compute: Some(compute),
            ..Knobs::default()
        };
        let trace =
            (program.trace("m", Platform::Cuda, &knobs)).unwrap_or_else(|e| panic!("{e:#}"));
        (trace.values.iter()).all(|value| match &value.ty {
            poem_ir::Ty::Tensor { dtype, .. } => *dtype == compute,
            poem_ir::Ty::Struct(_) => true,
        })
    };
    assert!(all_of(Dtype::F32));
    // (at bf16 what it states is f32)
    assert!(!all_of(Dtype::Bf16));
}
