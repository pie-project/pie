//! Enabled device limits, including restrictions imposed by the browser.
//! A subgroup size range makes no promise about local invocation order.
use crate::{BindingLimits, DispatchLimits};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Subgroups {
    pub min_width: u32,
    pub max_width: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Target {
    /// Platform watchdog where applicable. No throughput measurement can certify a safe submission.
    pub submission_timeout: Option<std::time::Duration>,
    pub launch: DispatchLimits,
    pub max_buffer_bytes: u64,
    pub storage: BindingLimits,
    pub uniform_offset_alignment: u64,
    pub max_uniform_binding_bytes: u64,
    pub shader_f16: bool,
    pub subgroups: Option<Subgroups>,
}
