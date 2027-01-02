//! Preserve the exact SM target. The CUDA emitter owns instruction
//! selection. A higher major version alone cannot prove compatibility.
use crate::DispatchLimits;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Variant {
    Base,
    Family,
    ArchitectureSpecific,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Sm {
    pub major: u8,
    pub minor: u8,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Target {
    pub sm: Sm,
    /// Hardware modes, in canonical order. The toolkit can support fewer.
    pub modes: Vec<Variant>,
    pub multiprocessors: Option<u32>,
    /// The launch ceiling includes opt-in memory. Check the function attribute at build.
    pub launch: DispatchLimits,
    pub default_shared_bytes: u64,
    pub shared_bytes_per_sm: Option<u64>,
    pub max_cluster_blocks: Option<u32>,
    pub cooperative_launch: bool,
    pub programmatic_dependent_launch: bool,
    pub mapped_host_reads: bool,
}
