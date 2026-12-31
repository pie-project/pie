//! Every op of the IR is fired behind another class's rows by the device
//! suites, or says why it is not: a new one without a pair fails here.

use poem::Platform;
use poem_compiler::testing::paired::{self, Laid};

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

/// Each way a case is laid out, no class reads rows made for another alone,
/// and a part fired by alone has no reader cut away with the others left on a
/// schedule it reads.
#[test]
fn every_way_a_case_is_laid_out_analyses() {
    let mut refused = Vec::new();
    for platform in PLATFORMS {
        for case in paired::CASES {
            let parts = case.trace(platform, Laid::Apart).1.len();
            let ways = [Laid::Apart, Laid::Served].into_iter();
            for laid in ways.chain((0..parts).map(Laid::Alone)) {
                let (trace, _) = case.trace(platform, laid);
                if let Err(why) = poem_compiler::analysis::analyze(&trace) {
                    let why = why.say(&trace);
                    refused.push(format!("{platform:?} `{}` {laid:?}: {why}", case.name));
                }
            }
        }
    }
    assert!(refused.is_empty(), "{}", refused.join("\n"));
}

#[test]
fn every_part_of_a_paired_fire_is_each_class_s_own() {
    let none: [(&str, usize); 0] = [];
    assert_eq!(paired::hollow(Platform::Cuda), none);
}
