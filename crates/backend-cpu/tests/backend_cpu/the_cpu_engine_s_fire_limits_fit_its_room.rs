//! The cpu engine's fire limits are fitted to the room its host leaves it
//! (`[engine.memory] budget_device` where stated), not stated constants: a
//! tighter room fits a narrower token top, every limit a rung of the
//! doubling lattice to the context, a lane a row at most and a seat a lane.

use poem::{Dtype, Platform};

#[test]
fn the_cpu_engine_s_fire_limits_fit_its_room() {
    let trace = poem_compiler::catalog::trace_of(
        "siglip2(layers=1)",
        Dtype::Bf16,
        Dtype::Bf16,
        Platform::Cuda,
    );
    let weights: u64 = (trace.params.iter())
        .map(|param| param.shape.iter().product::<u64>() * 4)
        .sum();
    let fit = |room: u64| {
        let mut budgets = engine::load::Budgets {
            max_context: 1024,
            ..engine::load::Budgets::default()
        };
        let host = backend_cpu::HostRoom {
            device: engine::load::Allowance {
                budget: Some(weights + room),
            },
            weights_held: false,
        };
        backend_cpu::fit_budgets(&trace, &mut budgets, host)
            .unwrap_or_else(|why| panic!("the host fits a fire: {why}"));
        budgets
    };
    let (tight, loose) = (fit(256 << 20), fit(8 << 30));
    assert!(
        tight.max_tokens < loose.max_tokens,
        "a tighter room fits a narrower top: {} against {}",
        tight.max_tokens,
        loose.max_tokens
    );
    for budgets in [&tight, &loose] {
        assert!(budgets.max_tokens.is_power_of_two() || budgets.max_tokens == 1024);
        assert!(budgets.max_lanes >= 1 && budgets.max_lanes <= budgets.max_tokens);
        assert_eq!(budgets.slots, budgets.max_lanes);
        assert_eq!(budgets.buckets.last(), Some(&budgets.max_tokens));
        assert!(
            budgets.max_voxels.is_some_and(|rows| rows > 0),
            "the vision reading's ceiling is fitted beside them"
        );
    }
}
