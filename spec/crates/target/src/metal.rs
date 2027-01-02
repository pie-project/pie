//! Apple GPU guarantees. ANE service access belongs to installed implementations.
//! The pipeline determines execution width and the actual thread ceiling.
use crate::{BindingLimits, DispatchLimits};

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Target {
    pub apple_family: Option<u16>,
    pub msl_version: (u16, u16),
    pub launch: DispatchLimits,
    pub buffers: BindingLimits,
    pub simdgroup_matrix: bool,
    pub tensor_ops: bool,
}
