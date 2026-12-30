//! Every op of the IR is fired behind another class's rows by the device
//! suites, or says why it is not: a new one without a pair fails here.

use poem::Platform;
use poem_compiler::testing::paired;

const PLATFORMS: [Platform; 4] = [
    Platform::Cuda,
    Platform::Metal,
    Platform::Vulkan,
    Platform::Wgpu,
];

#[test]
fn every_op_has_a_paired_fire() {
    for platform in PLATFORMS {
        assert_eq!(paired::uncovered(platform), [""; 0], "{platform:?}");
    }
}
