//! A launch reads an op's attributes by the names its kernel or its pattern
//! declares: any other name answers its default, whatever the op states.

#[test]
fn a_launch_reads_the_attributes_its_kernel_declares() {
    use poem_compiler::kernels::{builtin_patterns, builtin_specs, undeclared_attrs};
    let found: Vec<String> = ["cuda", "rocm", "metal", "vulkan", "wgpu", "cerebras", "xla"]
        .into_iter()
        .flat_map(|target| undeclared_attrs(builtin_patterns(target), builtin_specs(target)))
        .collect();
    assert!(found.is_empty(), "{}", found.join("\n"));
}
