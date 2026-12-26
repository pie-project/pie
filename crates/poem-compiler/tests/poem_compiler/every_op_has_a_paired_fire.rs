//! Every op of the IR is fired behind another class's rows by the device
//! suites, or says why it is not: a new one without a pair fails here.

use poem::Platform;
use poem_compiler::testing::paired;

#[test]
fn every_op_has_a_paired_fire() {
    for platform in [
        Platform::Cuda,
        Platform::Metal,
        Platform::Vulkan,
        Platform::Wgpu,
    ] {
        assert_eq!(paired::uncovered(platform), [""; 0], "{platform:?}");
    }
}
