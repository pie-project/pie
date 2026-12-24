//! A product computes in its activations' dtype and reads its weight
//! dequantized to it, so a weight is read at one compute dtype: a second
//! product reading it in another is refused at trace, by the weight's name.

use poem::Platform;
use poem::star::{Knobs, Program, Source};

#[test]
fn a_weight_is_read_at_one_compute_dtype() {
    let entry = r#"
def forward(s, inputs):
    x = inputs.input("x", dtype.f32, "row", 16)
    y = s.proj(x.cast(dtype.f16)).cast(dtype.f32) + s.proj(x.cast(dtype.bf16)).cast(dtype.f32)
    output("y", y)

def model():
    return program(struct(proj = linear(16, 8)), forward)
"#;
    let why = Program::open(
        &Source::files([("two.poem", entry.to_string())]).unwrap(),
        "two.poem",
    )
    .and_then(|p| p.trace("two", Platform::Cuda, &Knobs::default()))
    .expect_err("a weight read at two compute dtypes is refused");
    let why = format!("{why:#}");
    assert!(
        why.contains("`proj`") && why.contains("F16") && why.contains("Bf16"),
        "the refusal names the weight and both dtypes: {why}"
    );
}
