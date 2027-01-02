use kernel_codegen::Format;
use target::{Architecture, BindingLimits, DispatchLimits, cpu, wgpu, xla};

#[test]
fn output_format_depends_on_the_opened_interface() {
    let web = Architecture::WebGpu(wgpu::Target {
        submission_timeout: None,
        launch: DispatchLimits {
            workgroup: [256, 256, 64],
            max_threads: 256,
            grid: [65535; 3],
            shared_bytes: 16384,
        },
        max_buffer_bytes: 1 << 28,
        storage: BindingLimits {
            max_bytes: 1 << 27,
            max_bindings: 8,
            offset_alignment: 256,
            allow_overlap: false,
        },
        max_uniform_binding_bytes: 65536,
        uniform_offset_alignment: 256,
        shader_f16: false,
        subgroups: None,
    });
    let cpu = Architecture::Cpu(cpu::Target::Aarch64 {
        neon: true,
        dot_product: false,
        bf16: false,
        sve_bits: None,
    });
    let program = Architecture::Xla(xla::Target::Tpu {
        generation: Some(xla::Tpu::V6e),
        vmem_bytes: None,
        mxu_width: None,
        pinned_host_reads: false,
    });
    for format in [
        Format::Clif,
        Format::Wgsl,
        Format::SpirV,
        Format::Msl,
        Format::CudaCpp,
        Format::Ptx,
        Format::HipCpp,
    ] {
        assert_eq!(format.matches(&web), format == Format::Wgsl);
        assert_eq!(format.matches(&cpu), format == Format::Clif);
        assert!(!format.matches(&program));
    }
}
