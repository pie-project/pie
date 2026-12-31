//! A windowed program loaded with four lanes was refused, as the pass that
//! sizes its staged inputs lays a fire one rung past the runtime's largest:
//! "own-row pages of a windowed fire". What that fire writes is never read.
//! Over a dry device.

use poem::{Dtype, Platform};

#[test]
fn a_windowed_program_loads_with_few_lanes() {
    for lanes in [1, 2, 4] {
        let trace =
            poem_compiler::catalog::trace_of("gemma3", Dtype::Bf16, Dtype::Bf16, Platform::Xla);
        crate::common::dry(
            trace,
            poem_compiler::Budget::new(lanes, 2608),
            None,
            |boot| {
                boot.context = 2048;
                boot.slots = lanes;
                boot.steps = Some(crate::common::rules());
            },
        )
        .unwrap_or_else(|why| panic!("{lanes} lanes: {why}"));
    }
}
