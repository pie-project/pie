//! An op whose result may lie over what it reads does where that input dies
//! at it, and where the input is read again does not; nor on a WebGPU device
//! that refuses overlapping views, as a browser's does.

use poem_compiler::arena::Placement;
use poem_compiler::testing::paired::{Laid, OVER};
use poem_compiler::{Budget, Budgets, DeviceProfile, compile_axes};
use poem_ir::{Elemwise, Operation, Platform};

#[test]
fn a_result_lies_over_an_input_that_dies_at_its_op() {
    for (platform, overlap, folds) in [
        (Platform::Cuda, false, true),
        (Platform::Metal, false, true),
        (Platform::Vulkan, false, true),
        (Platform::Wgpu, false, false),
        (Platform::Wgpu, true, true),
    ] {
        let (trace, parts) = OVER.trace(platform, Laid::Served);
        let budgets = Budgets::of(Budget::new(1, 64));
        let profile = DeviceProfile {
            overlap,
            ..DeviceProfile::default()
        };
        let compiled = compile_axes(&trace, &budgets, &profile).expect("it plans");
        let over = (trace.nodes.iter())
            .filter(|node| {
                matches!(
                    node.op,
                    Operation::Elemwise(Elemwise::Unary { .. } | Elemwise::Binary { .. })
                )
            })
            .map(|node| {
                let (out, _) = node.op.over().expect("it states so");
                matches!(
                    compiled.arena.placements[out.0 as usize],
                    Placement::Alias(_)
                )
            });
        let over: Vec<bool> = over.collect();
        let want: Vec<bool> = (0..parts.len()).map(|at| folds && at % 2 == 0).collect();
        assert_eq!(over, want, "{platform:?}, overlap {overlap}");
    }
}
