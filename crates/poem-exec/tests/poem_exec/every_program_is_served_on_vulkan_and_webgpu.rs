//! Every program the repository ships asks what Vulkan's and WebGPU's one
//! shader library has: a load is not the first to say that an op has no
//! kernel there.

use poem_ir::Platform;

#[test]
fn every_program_is_served_on_vulkan_and_webgpu() {
    let refused: Vec<String> = [Platform::Vulkan, Platform::Wgpu]
        .into_iter()
        .flat_map(|platform| {
            let refused = poem_compiler::testing::refused(platform, false, |trace| {
                let stored = poem_exec::Stored {
                    at: &|_| None,
                    imports_at: &|_| true,
                };
                poem_exec::admit_on(platform, trace.clone(), &stored).err()
            });
            (refused.into_iter()).map(move |why| format!("{platform:?}: {why}"))
        })
        .collect();
    assert!(refused.is_empty(), "{}", refused.join("\n"));
}
