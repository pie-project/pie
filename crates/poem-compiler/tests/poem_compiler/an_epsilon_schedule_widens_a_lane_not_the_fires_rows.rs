//! An epsilon model's schedule (`epsilon_sigmas`) widens each timestep to its
//! release's train steps (`width · train_steps` f32 columns) on one row a
//! lane: the arena carves those columns at the fire's lanes, never at its
//! token rows, so a fire of a large picture's tokens owes the schedule
//! nothing past its lanes.

use poem_compiler::arena::Placement;
use poem_compiler::{Budget, Budgets, DeviceProfile, VoxelLadder, compile_axes};
use poem_ir::Platform;

#[test]
fn an_epsilon_schedule_widens_a_lane_not_the_fires_rows() {
    for name in [
        "sd15(size=base)-bf16-kv-bf16",
        "sdxl(size=base_1p0)-bf16-kv-bf16",
    ] {
        let trace = poem_compiler::testing::deployment(name)
            .try_trace(Platform::Cuda)
            .expect("traces");
        let budgets = Budgets::of(Budget::new(2, 8192)).with_voxels(VoxelLadder::new(4096, 1));
        let compiled = compile_axes(&trace, &budgets, &DeviceProfile::default()).expect("compiles");
        let widened: Vec<_> = (compiled.arena.placements.iter())
            .filter_map(|placement| match placement {
                Placement::Arena { rows, width, .. } if *width >= 64 * 1000 => Some(*rows),
                _ => None,
            })
            .collect();
        assert!(
            !widened.is_empty(),
            "{name}: its schedule widens to its train steps"
        );
        assert!(
            widened.iter().all(|rows| rows.max(&budgets) <= 2),
            "{name}: the widened schedule is carved at {widened:?}, past the fire's 2 lanes"
        );
    }
}
