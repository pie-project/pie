use dtype::Scalar::{BF16, F16, F32};
use target::{Architecture, BindingLimits, DispatchLimits, vulkan, wgpu, xla};

const STORAGE: BindingLimits = BindingLimits {
    max_bytes: 1024,
    max_bindings: 4,
    offset_alignment: 256,
    allow_overlap: false,
};
const GPU: DispatchLimits = DispatchLimits {
    workgroup: [256, 256, 64],
    max_threads: 256,
    grid: [64; 3],
    shared_bytes: 8192,
};

#[test]
fn view_and_table_limits_are_independent() {
    assert!(STORAGE.permits_view(256, 1024));
    assert!(!STORAGE.permits_view(257, 1));
    assert!(!STORAGE.permits_view(0, 1025));
    assert!(!STORAGE.permits_view(u64::MAX - 255, 256));
    assert!(STORAGE.permits_table(4, false));
    assert!(!STORAGE.permits_table(5, false));
    assert!(!STORAGE.permits_table(2, true));
}

#[test]
fn dispatch_checks_dimensions_product_and_storage() {
    assert!(GPU.permits([16, 16, 1], [64; 3], 8192));
    assert!(!GPU.permits([16, 17, 1], [1; 3], 0));
    assert!(!GPU.permits([1, 1, 65], [1; 3], 0));
    assert!(!GPU.permits([1; 3], [1, 0, 1], 0));
    assert!(!GPU.permits([1; 3], [65, 1, 1], 0));
    assert!(!GPU.permits([1; 3], [1; 3], 8193));
    let huge = DispatchLimits {
        workgroup: [u32::MAX; 3],
        ..GPU
    };
    assert!(!huge.permits([65536, 65536, 1], [1; 3], 0));
}

#[test]
fn same_adapter_with_different_enabled_features_changes_assumptions() {
    let mut device = wgpu::Target {
        submission_timeout: None,
        launch: GPU,
        max_buffer_bytes: 4096,
        storage: STORAGE,
        uniform_offset_alignment: 256,
        max_uniform_binding_bytes: 1024,
        shader_f16: false,
        subgroups: None,
    };
    let base = Architecture::WebGpu(device.clone());
    assert_eq!(base.binding_limits(), Some(&STORAGE));
    assert_eq!(base.dispatch_limits(), Some(&GPU));
    device.shader_f16 = true;
    assert_ne!(base, Architecture::WebGpu(device));
}

#[test]
fn default_width_does_not_grant_size_control() {
    let mut group = vulkan::Subgroup {
        default_width: 32,
        min_width: 8,
        required_sizes: None,
        shuffle: true,
        shuffle_relative: false,
        arithmetic: true,
    };
    assert!(group.guarantees_at_least(8));
    assert!(!group.guarantees_at_least(32));
    assert!(!group.can_request(32));
    group.required_sizes = Some((16, 64));
    assert!(group.can_request(32));
    assert!(!group.can_request(24));
    assert!(!group.can_request(128));
}

#[test]
fn matrix_combinations_do_not_form_a_cross_product() {
    let half = vulkan::CooperativeMatrix {
        scope: vulkan::Scope::Subgroup,
        mnk: [16; 3],
        a: F16,
        b: F16,
        accumulator: F32,
        result: F32,
        saturating: false,
    };
    let bf = vulkan::CooperativeMatrix {
        a: BF16,
        b: BF16,
        ..half
    };
    let mixed = vulkan::CooperativeMatrix { a: BF16, ..half };
    assert!(![half, bf].contains(&mixed));
}

#[test]
fn a_program_without_known_geometry_has_no_gpu_defaults() {
    let t = Architecture::Xla(xla::Target::Tpu {
        generation: None,
        vmem_bytes: None,
        mxu_width: None,
        pinned_host_reads: false,
    });
    assert!(t.dispatch_limits().is_none());
    assert!(t.binding_limits().is_none());
}
