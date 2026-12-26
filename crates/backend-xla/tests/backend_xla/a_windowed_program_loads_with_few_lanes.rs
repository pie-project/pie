//! A windowed program loaded with four lanes was refused, as the pass that
//! sizes its staged inputs lays a fire one rung past the runtime's largest:
//! "own-row pages of a windowed fire". What that fire writes is never read.
//! Over a dry device.

use std::path::Path;

use backend_xla::{Boot, DeviceBoot, Shell};
use poem::{Dtype, Platform};

#[test]
fn a_windowed_program_loads_with_few_lanes() {
    let contract = checkpoint::contract::ModelContract {
        alignment: 1,
        tensors: Vec::new(),
        groups: Vec::new(),
        factors: Default::default(),
    };
    for lanes in [1, 2, 4] {
        let trace =
            poem_compiler::catalog::trace_of("gemma3", Dtype::Bf16, Dtype::Bf16, Platform::Xla);
        Shell::load_dry(
            Boot {
                trace,
                contract: &contract,
                checkpoint: Path::new("/dev/null"),
                budget: poem_compiler::Budget::new(lanes, 2608),
                patches: None,
                page_size: 16,
                context: 2048,
                slots: lanes,
                kv_budget: None,
                allowance: engine::Allowance::WHOLE,
                device: &DeviceBoot::default(),
                steps: Some(&engine::StepRules::runtime()),
            },
            None,
            false,
        )
        .unwrap_or_else(|why| panic!("{lanes} lanes: {why}"));
    }
}
