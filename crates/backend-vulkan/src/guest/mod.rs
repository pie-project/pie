//! The shared guest forms ([`backend_gpu::guest`]) bound to Vulkan: a
//! stage's WGSL lowers to SPIR-V.

use backend_gpu::guest::Refused;

impl backend_gpu::guest::Lower for crate::device::Api {
    type Code = Vec<u32>;

    fn lower(stage: usize, source: String) -> Result<Vec<u32>, Refused> {
        lower(stage, &source, &stage_layout())
    }
}

/// How a pipeline layout binds a buffer, which the shader's declaration of
/// that binding must match: a mismatch is invalid usage a driver may run
/// anyway, slowly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Slot {
    Storage,
    Uniform,
    /// A uniform bound at a dynamic offset a dispatch: a step's node, rung
    /// and selector.
    Stepped,
}

/// The layout every guest pipeline binds (group 0): the status, the
/// tables and the heap storage buffers, and the step's record a uniform at
/// its offset.
#[must_use]
pub fn stage_layout() -> Vec<(u32, Slot)> {
    use backend_gpu::guest::session::{HEAP_BINDING, STATUS_BINDING, STEP_BINDING, TABLES_BINDING};
    vec![
        (STATUS_BINDING, Slot::Storage),
        (TABLES_BINDING, Slot::Storage),
        (HEAP_BINDING, Slot::Storage),
        (STEP_BINDING, Slot::Stepped),
    ]
}

/// The binding of group 1, the fire's readout seat
/// (`eta_compiler::codegen::wgsl_rows`): a storage buffer the steps read.
pub const SEAT_BINDING: u32 = 0;

/// The descriptor type a layout binds `slot` as.
#[cfg(feature = "vulkan")]
#[must_use]
pub fn descriptor_type(slot: Slot) -> ash::vk::DescriptorType {
    match slot {
        Slot::Storage => ash::vk::DescriptorType::STORAGE_BUFFER,
        Slot::Uniform => ash::vk::DescriptorType::UNIFORM_BUFFER,
        Slot::Stepped => ash::vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC,
    }
}

/// Lowers `source` to SPIR-V for a pipeline whose layout binds `layout`
/// (group 0); refused where a buffer the shader declares is not bound as it
/// declares it.
#[cfg(feature = "vulkan")]
pub fn lower(stage: usize, source: &str, layout: &[(u32, Slot)]) -> Result<Vec<u32>, Refused> {
    let refuse = |why: String| Refused::Lowering { stage, why };
    let module =
        naga::front::wgsl::parse_str(source).map_err(|e| refuse(e.emit_to_string(source)))?;
    for (_, global) in module.global_variables.iter() {
        let Some(binding) = &global.binding else {
            continue;
        };
        let declared = match global.space {
            naga::AddressSpace::Storage { .. } => Slot::Storage,
            naga::AddressSpace::Uniform => Slot::Uniform,
            _ => continue,
        };
        let bound =
            match binding.group {
                0 => layout
                    .iter()
                    .find(|(at, _)| *at == binding.binding)
                    .map(|&(_, slot)| match slot {
                        Slot::Stepped => Slot::Uniform,
                        other => other,
                    }),
                1 if binding.binding == SEAT_BINDING => Some(Slot::Storage),
                _ => None,
            };
        if bound != Some(declared) {
            return Err(refuse(format!(
                "binding {}.{} is declared {declared:?} and the pipeline layout binds {bound:?}",
                binding.group, binding.binding
            )));
        }
    }
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .map_err(|e| refuse(e.emit_to_string(source)))?;
    // Restrict clamps every index into its binding, as wgpu's checked naga does:
    // the heap binding is this instance's range of a pool segment it shares, and
    // robustBufferAccess, where present, only keeps a stray access in the buffer.
    let restrict = naga::proc::BoundsCheckPolicy::Restrict;
    let options = naga::back::spv::Options {
        bounds_check_policies: naga::proc::BoundsCheckPolicies {
            index: restrict,
            buffer: restrict,
            image_load: restrict,
            binding_array: naga::proc::BoundsCheckPolicy::Unchecked,
        },
        ..naga::back::spv::Options::default()
    };
    naga::back::spv::write_vec(&module, &info, &options, None).map_err(|e| refuse(e.to_string()))
}

#[cfg(not(feature = "vulkan"))]
pub fn lower(stage: usize, _source: &str, _layout: &[(u32, Slot)]) -> Result<Vec<u32>, Refused> {
    Err(Refused::Lowering {
        stage,
        why: "this build carries no Vulkan device".to_string(),
    })
}

#[cfg(feature = "vulkan")]
pub mod run;
#[cfg(feature = "vulkan")]
pub mod session;
#[cfg(feature = "vulkan")]
pub mod widen;

#[cfg(all(test, feature = "vulkan"))]
mod tests {
    use super::*;
    use backend_gpu::guest::widen::{STORAGE_SOURCE, UNIFORM_SOURCE};

    /// Every step call lowers against the guest layout: group 0, and the
    /// readout seat its chains read where an output lies in it (group 1,
    /// [`SEAT_BINDING`]).
    #[test]
    fn every_step_call_lowers_against_the_guest_layout() {
        let layout = stage_layout();
        let calls = backend_gpu::guest::step_calls();
        assert!(calls > 0);
        let refused: Vec<String> = (0..calls)
            .filter_map(|call| {
                let Some(source) = backend_gpu::guest::step_module(call) else {
                    return Some(format!("no step call {call}"));
                };
                assert!(
                    source.contains("var<storage, read>       seat"),
                    "call {call}"
                );
                lower(call, &source, &layout)
                    .err()
                    .map(|why| why.to_string())
            })
            .collect();
        assert!(refused.is_empty(), "{refused:#?}");
    }

    #[test]
    fn a_binding_declared_unlike_its_layout_refuses_to_lower() {
        let storage = [(0, Slot::Storage), (1, Slot::Storage), (2, Slot::Storage)];
        assert!(lower(0, STORAGE_SOURCE, &storage).is_ok());
        let refused = lower(0, UNIFORM_SOURCE, &storage).expect_err("binding 2 is a uniform");
        assert!(refused.to_string().contains("binding 0.2"), "{refused}");
    }
}
