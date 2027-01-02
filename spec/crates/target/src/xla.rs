//! XLA is the program interface. The client identifies the accelerator.
//! Without verified geometry only use lowerings independent of that geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Tpu {
    V4,
    V5e,
    V5p,
    V6e,
    V7,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Target {
    Tpu {
        generation: Option<Tpu>,
        vmem_bytes: Option<u64>,
        mxu_width: Option<u32>,
        pinned_host_reads: bool,
    },
}
