//! Each block of a UNet reads the keys and values its text projects to, and
//! they are projected just ahead of it (`poem_ir::units::gather`), an adapter
//! correcting them or not: never every block's at once, held across the
//! whole way through.

use poem_compiler::{Budget, Budgets, DeviceProfile, VoxelLadder, compile_axes};
use poem_ir::Platform;

#[test]
fn a_unet_s_text_keys_run_by_their_readers_under_adapters() {
    let plain = poem_compiler::testing::deployment("sdxl(size=base_1p0)-bf16-kv-bf16");
    let linears = (plain.program().program.read_linears()).expect("the entry names its linears");
    let adapted = plain.adapting(linears.into_iter().map(|l| (l.path, 64)).collect());
    let arena = |deployment: &poem_compiler::catalog::Deployment| {
        let trace =
            (deployment.try_trace(Platform::Metal)).unwrap_or_else(|why| panic!("{}", why.0));
        // (a picture of 1024 pixels a side, its text beside it)
        let budgets = Budgets::of(Budget::new(2, 32_922)).with_voxels(VoxelLadder::new(32_922, 1));
        (compile_axes(&trace, &budgets, &DeviceProfile::default()))
            .unwrap_or_else(|why| panic!("the UNet compiles: {why}"))
            .arena
            .bytes
    };
    let (alone, corrected) = (arena(&plain), arena(&adapted));
    assert!(
        corrected < 2 * alone,
        "a place for an adapter at every linear takes the arena from {alone} bytes to {corrected}"
    );
}
