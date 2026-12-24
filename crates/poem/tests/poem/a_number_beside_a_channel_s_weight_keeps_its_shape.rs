//! A number beside a per-channel weight (Snake's `alpha + 1e-9`, either
//! side, by any of `+ - * /`) traces as the weight's own `[C]` row, which
//! every backend broadcasts channel for channel; a `[C, 1]` column, read by
//! a `[rows, C]` plane row for row, is what it must not be.

use poem::Platform;
use poem::star::{Knobs, Program, Source};
use poem_ir::{Dim, Elemwise, Operation, Ty};

#[test]
fn a_number_beside_a_channel_s_weight_keeps_its_shape() {
    for sum in [
        "s.alpha + 1e-9",
        "1e-9 + s.alpha",
        "s.alpha - 1.0",
        "2.0 * s.alpha",
        "s.alpha / 2.0",
        "s.alpha.cast(dtype.f32) + 1e-9",
    ] {
        let entry = format!(
            r#"
def forward(s, inputs):
    x = s.embed(inputs.tokens()).cast(dtype.f32)
    output("y", ops.gather.rows(x / ({sum}), inputs.readout_rows()))

def model():
    return program(struct(embed = embed(32, 8), alpha = weight([8], dtype.f32)), forward)
"#
        );
        let trace = Program::open(
            &Source::files([("snake.poem", entry)]).unwrap(),
            "snake.poem",
        )
        .and_then(|p| p.trace("snake", Platform::Cuda, &Knobs::default()))
        .unwrap_or_else(|e| panic!("`{sum}`: {e:#}"));
        let numbers: Vec<_> = (trace.nodes.iter())
            .filter_map(|n| match &n.op {
                Operation::Elemwise(Elemwise::Fill { y, .. }) => {
                    Some(&trace.values[y.0 as usize].ty)
                }
                _ => None,
            })
            .collect();
        assert_eq!(numbers.len(), 1, "`{sum}`: one number");
        let Ty::Tensor { shape, .. } = numbers[0] else {
            panic!("`{sum}`: a tensor")
        };
        assert_eq!(
            shape,
            &vec![Dim::Const(8)],
            "`{sum}`: the number is the weight's row"
        );
        let Ty::Tensor { shape, .. } = &trace.values[trace.outputs[0].value.0 as usize].ty else {
            panic!("`{sum}`: a tensor")
        };
        assert_eq!(
            shape[1..],
            [Dim::Const(8)],
            "`{sum}`: each row its 8 channels"
        );
    }
}
