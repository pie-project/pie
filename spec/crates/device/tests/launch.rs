use device::launch::{Function, indirect};
use program::{Cuda, Dispatch, Geometry, Width};
use target::{Architecture, BindingLimits, DispatchLimits, cuda, metal, rocm, wgpu};

const LIMITS: DispatchLimits = DispatchLimits {
    workgroup: [512; 3],
    max_threads: 512,
    grid: [64; 3],
    shared_bytes: 8192,
};
const STORAGE: BindingLimits = BindingLimits {
    max_bytes: 8192,
    max_bindings: 16,
    offset_alignment: 4,
    allow_overlap: true,
};
const FUNCTION: Function = Function {
    max_threads: 256,
    subgroup: Some(Width::Exact(32)),
    linear_lanes: false,
    static_shared_bytes: 4096,
    max_dynamic_shared_bytes: 4096,
};
fn dispatch() -> Dispatch {
    Dispatch {
        workgroup: [256, 1, 1],
        geometry: Geometry::Groups([1; 3]),
        dynamic_shared_bytes: 4096,
        width: Some(Width::Exact(32)),
        requires_linear_lanes: false,
        cuda: None,
    }
}

#[test]
fn pipeline_can_narrow_but_never_widen_launch_limits() {
    let t = Architecture::Metal(metal::Target {
        apple_family: None,
        msl_version: (3, 0),
        simdgroup_matrix: false,
        tensor_ops: false,
        launch: LIMITS,
        buffers: STORAGE,
    });
    let mut d = dispatch();
    assert!(FUNCTION.permits(&t, &d));
    for f in [
        Function {
            max_threads: 128,
            ..FUNCTION
        },
        Function {
            subgroup: None,
            ..FUNCTION
        },
        Function {
            subgroup: Some(Width::Exact(64)),
            ..FUNCTION
        },
        Function {
            subgroup: Some(Width::AtLeast(32)),
            ..FUNCTION
        },
        Function {
            max_dynamic_shared_bytes: 2048,
            ..FUNCTION
        },
        Function {
            static_shared_bytes: 4097,
            ..FUNCTION
        },
        Function {
            static_shared_bytes: u64::MAX,
            ..FUNCTION
        },
    ] {
        assert!(!f.permits(&t, &d))
    }
    d.geometry = Geometry::Groups([65, 1, 1]);
    assert!(!FUNCTION.permits(&t, &d));
    d.geometry = Geometry::Threads([257, 1, 1]);
    assert_eq!(d.groups(), Some([2, 1, 1]));
    assert!(FUNCTION.permits(&t, &d));
    for offset in [0, 16] {
        d.geometry = Geometry::Indirect {
            control: 0,
            offset,
            max_groups: [3, 1, 1],
        };
        assert!(FUNCTION.permits(&t, &d));
        assert!(indirect(&d.geometry, offset + 12, [0, 1, 1]));
        assert!(!indirect(&d.geometry, offset + 11, [1, 1, 1]));
        assert!(!indirect(&d.geometry, offset + 12, [4, 1, 1]));
    }
}

#[test]
fn built_width_cannot_enable_a_missing_feature_or_prove_lane_order() {
    let mut d = dispatch();
    let gpu = Architecture::Rocm(rocm::Target {
        gfx: rocm::Gfx {
            major: 11,
            minor: 0,
            stepping: 0,
            xnack: None,
            sram_ecc: None,
        },
        wave32: true,
        wave64: false,
        launch: LIMITS,
        mapped_host_reads: false,
        compute_units: None,
    });
    assert!(FUNCTION.permits(&gpu, &d));
    d.width = Some(Width::Exact(64));
    assert!(
        !Function {
            subgroup: Some(Width::Exact(64)),
            ..FUNCTION
        }
        .permits(&gpu, &d)
    );
    let mut web = wgpu::Target {
        submission_timeout: None,
        launch: LIMITS,
        max_buffer_bytes: 16384,
        storage: STORAGE,
        uniform_offset_alignment: 256,
        max_uniform_binding_bytes: 4096,
        shader_f16: false,
        subgroups: None,
    };
    d.width = Some(Width::Exact(32));
    assert!(!FUNCTION.permits(&Architecture::WebGpu(web.clone()), &d));
    web.subgroups = Some(wgpu::Subgroups {
        min_width: 32,
        max_width: 64,
    });
    let t = Architecture::WebGpu(web);
    assert!(!FUNCTION.permits(&t, &d));
    d.width = Some(Width::AtLeast(32));
    assert!(FUNCTION.permits(&t, &d));
    d.requires_linear_lanes = true;
    assert!(!FUNCTION.permits(&t, &d));
}

#[test]
fn cuda_mode_cluster_and_flags_are_independent() {
    use cuda::Variant::*;
    let t = Architecture::Cuda(cuda::Target {
        sm: cuda::Sm {
            major: 10,
            minor: 0,
        },
        modes: vec![Base, Family],
        multiprocessors: None,
        launch: LIMITS,
        default_shared_bytes: 4096,
        shared_bytes_per_sm: None,
        max_cluster_blocks: Some(4),
        cooperative_launch: true,
        programmatic_dependent_launch: false,
        mapped_host_reads: true,
    });
    let mut d = dispatch();
    let mode = |mode, dependent| {
        Some(Cuda {
            mode,
            minimum_toolkit: (12, 8),
            cluster: Some([2, 1, 1]),
            cooperative: true,
            dependent,
        })
    };
    d.cuda = mode(Family, false);
    assert!(!FUNCTION.permits(&t, &d));
    d.geometry = Geometry::Groups([4, 1, 1]);
    assert!(FUNCTION.permits(&t, &d));
    d.cuda = mode(Base, true);
    assert!(!FUNCTION.permits(&t, &d));
    d.cuda = mode(ArchitectureSpecific, false);
    assert!(!FUNCTION.permits(&t, &d));
}
