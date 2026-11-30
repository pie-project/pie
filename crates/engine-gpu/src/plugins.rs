//! Layer-1 `.wgsl` / `.spv` drop-in kernel validation and WebGPU storage-buffer
//! admission gate (N6.1c).
//!
//! Enforces the WebGPU `max_storage_buffers_per_shader_stage` limit (default 8)
//! *before* `CoverSelect` / Arena carving so exceeding kernels cleanly decline
//! to the next candidate or primitive Reference Floor instead of failing at
//! pipeline creation time.

use poem_ir::{GenericLaunchSpec, KernelImpl, KernelSpec, LaunchArg, LaunchPass};

/// Conservative WebGPU v1 baseline (`maxStorageBuffersPerShaderStage = 8`).
pub const WEBGPU_DEFAULT_MAX_STORAGE_BUFFERS: u32 = 8;

/// SPIR-V little-endian magic number (`0x07230203`).
pub const SPIRV_MAGIC: u32 = 0x0723_0203;

/// Shader binary format detected from a Layer-1 `GenericLaunchSpec`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShaderFormat {
    Wgsl,
    SpirV,
}

/// Counts the number of storage buffer bindings required by one Layer-1 compute
/// shader pass (`InPtr`, `OutPtr`, `ScratchPtr`, `ZeroedScratchPtr`).
#[must_use]
pub fn count_storage_buffers(pass: &LaunchPass) -> u32 {
    pass.args
        .iter()
        .filter(|a| {
            matches!(
                a,
                LaunchArg::InPtr { .. }
                    | LaunchArg::OutPtr { .. }
                    | LaunchArg::ScratchPtr
                    | LaunchArg::ZeroedScratchPtr
            )
        })
        .count() as u32
}

/// Detects whether `spec`'s payload is SPIR-V bytecode or UTF-8 WGSL source.
pub fn detect_shader_format(spec: &GenericLaunchSpec) -> Result<ShaderFormat, String> {
    if spec.binary_bytes.len() >= 4 {
        let magic = u32::from_le_bytes([
            spec.binary_bytes[0],
            spec.binary_bytes[1],
            spec.binary_bytes[2],
            spec.binary_bytes[3],
        ]);
        if magic == SPIRV_MAGIC {
            if !spec.binary_bytes.len().is_multiple_of(4) {
                return Err(format!(
                    "SPIR-V binary `{}` byte length {} is not a multiple of 4",
                    spec.binary,
                    spec.binary_bytes.len()
                ));
            }
            return Ok(ShaderFormat::SpirV);
        }
    }
    if spec.binary.ends_with(".spv") {
        return Err(format!(
            "binary `{}` has `.spv` extension but invalid SPIR-V magic",
            spec.binary
        ));
    }
    std::str::from_utf8(&spec.binary_bytes).map_err(|e| {
        format!(
            "WGSL shader `{}` is not valid UTF-8: {e}",
            spec.binary
        )
    })?;
    Ok(ShaderFormat::Wgsl)
}

/// Validates that every compute pass inside `spec` fits within the device's
/// `max_storage_buffers_per_shader_stage` limit.
pub fn validate_webgpu_storage_buffer_limit(
    spec: &KernelSpec,
    max_storage_buffers: u32,
) -> Result<(), String> {
    validate_impl_limit(&spec.symbol, &spec.impl_, max_storage_buffers)
}

fn validate_impl_limit(
    symbol: &str,
    kimpl: &KernelImpl,
    max_storage_buffers: u32,
) -> Result<(), String> {
    match kimpl {
        KernelImpl::GpuLaunch(g) => {
            for pass in &g.passes {
                let n = count_storage_buffers(pass);
                if n > max_storage_buffers {
                    return Err(format!(
                        "GPU kernel `{symbol}` pass `{}` binds {n} storage buffers, exceeding \
                         device limit max_storage_buffers_per_shader_stage={max_storage_buffers}",
                        pass.entry
                    ));
                }
            }
            Ok(())
        }
        KernelImpl::ByBucketRows(arms) => {
            for arm in arms {
                validate_impl_limit(symbol, &arm.impl_, max_storage_buffers)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// Pre-Arena spec filter dropping any `GpuLaunch` spec that exceeds the device's
/// `max_storage_buffers_per_shader_stage` limit.
#[must_use]
pub fn filter_specs_for_gpu_limits(
    specs: Vec<KernelSpec>,
    max_storage_buffers: u32,
) -> Vec<KernelSpec> {
    specs
        .into_iter()
        .filter(|s| {
            if let Err(msg) = validate_webgpu_storage_buffer_limit(s, max_storage_buffers) {
                tracing::warn!("{msg}; falling back before Arena carving");
                false
            } else {
                true
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use poem_ir::{LaunchPass, ScratchSpec};

    #[test]
    fn webgpu_storage_buffer_limit_rejects_oversized_wgsl_kernel_before_arena() {
        let mut spec = KernelSpec::builtin("wgpu", "acme.wide_fusion", "");
        let mut args: Vec<LaunchArg> = (0..9)
            .map(|i| LaunchArg::InPtr {
                slot: format!("in{i}"),
                offset_by_window: true,
            })
            .collect();
        args.push(LaunchArg::LiveRows);
        let launch = GenericLaunchSpec {
            binary: "wide.wgsl".into(),
            binary_bytes: b"@compute @workgroup_size(64) fn main() {}".to_vec(),
            step_prepare: None,
            passes: vec![LaunchPass {
                source: "wide.wgsl".into(),
                entry: "main".into(),
                grid: [1, 1, 1],
                block: [64, 1, 1],
                max_dynamic_smem: 0,
                shared_mem_bytes: 0,
                arch_accelerated: false,
                constants: Vec::new(),
                threadgroup_mem: Vec::new(),
                args,
            }],
            scratch: ScratchSpec::default(),
        };
        assert_eq!(detect_shader_format(&launch).unwrap(), ShaderFormat::Wgsl);
        spec.impl_ = KernelImpl::GpuLaunch(launch);

        // 9 storage buffers > WebGPU default limit of 8 -> rejected!
        assert!(validate_webgpu_storage_buffer_limit(&spec, WEBGPU_DEFAULT_MAX_STORAGE_BUFFERS).is_err());
        assert!(filter_specs_for_gpu_limits(vec![spec.clone()], 8).is_empty());

        // Vulkan / high-limit device (16 storage buffers) -> admitted!
        assert!(validate_webgpu_storage_buffer_limit(&spec, 16).is_ok());
        assert_eq!(filter_specs_for_gpu_limits(vec![spec], 16).len(), 1);
    }

    #[test]
    fn spirv_magic_detection_accepts_valid_and_rejects_corrupt_spv() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&SPIRV_MAGIC.to_le_bytes());
        bytes.extend_from_slice(&0x0001_0500u32.to_le_bytes());
        let ok = GenericLaunchSpec {
            binary: "norm.spv".into(),
            binary_bytes: bytes,
            step_prepare: None,
            passes: vec![],
            scratch: ScratchSpec::default(),
        };
        assert_eq!(detect_shader_format(&ok).unwrap(), ShaderFormat::SpirV);

        let bad = GenericLaunchSpec {
            binary: "norm.spv".into(),
            binary_bytes: b"not spirv".to_vec(),
            step_prepare: None,
            passes: vec![],
            scratch: ScratchSpec::default(),
        };
        assert!(detect_shader_format(&bad).is_err());
    }
}
