//! Geometry available to a wafer program. Routing and placement belong
//! to compiler-cerebras. Estimates of code size are not fabric limits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Wafer {
    Wse2,
    Wse3,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Target {
    pub wafer: Wafer,
    /// Gross authorized rectangle. Placement subtracts offsets and service margins once.
    pub fabric: [u32; 2],
    pub bytes_per_pe: u64,
    pub routing_colors: u16,
    pub input_queues: u16,
    pub output_queues: u16,
}
