//! A number beside a bf16 or f16 tensor retypes nothing: `x - 1.0` lands
//! at `x`'s dtype, either side, by any of `+ - * /`, as torch's Python
//! scalar beside a half tensor. The number itself stays an f32 fill, the
//! unrounded operand torch's f32 opmath computes with. A number that
//! promoted the op to f32 would carry every op after it in f32, rounding
//! nowhere the release rounds.

use poem::Platform;
use poem::star::{Knobs, Program, Source};
use poem_ir::{Dtype, Elemwise, Operation, Ty};

fn dtype(ty: &Ty) -> Dtype {
    match ty {
        Ty::Tensor { dtype, .. } => *dtype,
        other => panic!("a tensor, not {other:?}"),
    }
}

#[test]
fn a_number_beside_a_tensor_keeps_its_dtype() {
    for (held, want) in [("bf16", Dtype::Bf16), ("f16", Dtype::F16)] {
        for sum in ["x - 1.0", "x + 1e-6", "1e-6 + x", "0.5 * x", "x / 3.0"] {
            let entry = format!(
                r#"
def forward(s, inputs):
    x = s.embed(inputs.tokens()).cast(dtype.{held})
    output("y", ops.gather.rows(({sum}).cast(dtype.f32), inputs.readout_rows()))

def model():
    return program(struct(embed = embed(32, 8)), forward)
"#
            );
            let trace = Program::open(&Source::files([("x.poem", entry)]).unwrap(), "x.poem")
                .and_then(|p| p.trace("x", Platform::Cuda, &Knobs::default()))
                .unwrap_or_else(|e| panic!("`{sum}` at {held}: {e:#}"));
            let ty = |id: poem_ir::ValueId| &trace.values[id.0 as usize].ty;
            let filled: Vec<_> = (trace.nodes.iter())
                .filter_map(|n| match &n.op {
                    Operation::Elemwise(Elemwise::Fill { y, .. }) => Some(*y),
                    _ => None,
                })
                .collect();
            assert_eq!(filled.len(), 1, "`{sum}` at {held}: one number");
            assert_eq!(
                dtype(ty(filled[0])),
                Dtype::F32,
                "`{sum}` at {held}: the number unrounded"
            );
            let landed: Vec<_> = (trace.nodes.iter())
                .filter_map(|n| match &n.op {
                    Operation::Elemwise(Elemwise::Binary { x, y, z, .. })
                        if filled.contains(x) || filled.contains(y) =>
                    {
                        Some(dtype(ty(*z)))
                    }
                    _ => None,
                })
                .collect();
            assert_eq!(
                landed,
                [want],
                "`{sum}` at {held}: lands at the tensor's dtype"
            );
        }
    }
}
