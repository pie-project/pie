//! A model the cpu engine's budgets do not compile (its lanes read voxels,
//! which no budget here states) is refused by name, not served with no
//! lanes, every reading of which would answer empty.

use poem::ops::conv;
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows};
use poem_ir::InputAxis;

struct Pool;

impl ForwardHybrid for Pool {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let g = inputs.grid();
        let x = inputs.input("voxels", Dtype::Bf16, InputAxis::Voxel, 3, None);
        let (y, yg) = conv::max_down(&x, &g, [2, 2, 2]);
        poem::output("y", &y, Some(&yg));
    }
}

#[test]
fn a_model_the_engine_does_not_compile_is_refused_by_name() {
    let trace = poem::trace_hybrid("voxel-pool", &Pool, Platform::Cuda);
    let why = backend_cpu::compile_trace_metadata(&trace, &engine::load::Budgets::default())
        .expect_err("a voxel model under no voxel budget compiles to no lanes");
    assert!(
        why.contains("the cpu engine does not compile `voxel-pool`"),
        "the refusal names the engine and the model: {why}"
    );
}
