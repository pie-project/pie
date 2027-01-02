//! Effective compute features of one logical Vulkan device.
use crate::{BindingLimits, DispatchLimits};
use dtype::Scalar;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Subgroup {
    pub default_width: u32,
    /// Lower bound across ordinary compute pipelines without an explicit width.
    /// A driver may select a smaller width than its reported default.
    pub min_width: u32,
    /// Inclusive power-of-two bounds when compute can request a width.
    pub required_sizes: Option<(u32, u32)>,
    pub shuffle: bool,
    pub shuffle_relative: bool,
    pub arithmetic: bool,
}

impl Subgroup {
    /// This says nothing about active lanes or their order.
    pub fn guarantees_at_least(&self, lanes: u32) -> bool {
        lanes > 0 && lanes <= self.min_width
    }

    pub fn can_request(&self, width: u32) -> bool {
        width.is_power_of_two()
            && self
                .required_sizes
                .is_some_and(|(lo, hi)| (lo..=hi).contains(&width))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Scope {
    Subgroup,
    Workgroup,
}

/// One advertised, enabled and usable cooperative matrix combination.
/// Preserve the tuple. Independent lists would invent unsupported products.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CooperativeMatrix {
    pub scope: Scope,
    pub mnk: [u32; 3],
    pub a: Scalar,
    pub b: Scalar,
    pub accumulator: Scalar,
    pub result: Scalar,
    pub saturating: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Target {
    /// Platform watchdog where applicable. No throughput measurement can certify a safe submission.
    pub submission_timeout: Option<std::time::Duration>,
    pub spirv_version: (u8, u8),
    pub launch: DispatchLimits,
    pub storage: BindingLimits,
    /// Independent ceilings. Unknown bounds require device confirmation.
    pub max_buffer_bytes: Option<u64>,
    pub max_allocation_bytes: Option<u64>,
    pub int64: bool,
    pub storage8: bool,
    pub storage16: bool,
    pub int16: bool,
    pub float16: bool,
    pub bfloat16: bool,
    pub vulkan_memory_model: bool,
    pub device_scope: bool,
    pub subgroup: Option<Subgroup>,
    /// Canonical order without duplicates. Implementation-specific probes
    /// can still exclude a kernel that uses a listed combination.
    pub matrices: Vec<CooperativeMatrix>,
}
