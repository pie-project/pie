//! The gfx processor and execution modes determine which wave and
//! matrix instructions can be considered. Preserve FP8 encoding semantics.
use crate::DispatchLimits;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Gfx {
    pub major: u8,
    pub minor: u8,
    /// Hexadecimal stepping, including the A in gfx90a.
    pub stepping: u8,
    pub xnack: Option<bool>,
    pub sram_ecc: Option<bool>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Target {
    pub gfx: Gfx,
    pub compute_units: Option<u32>,
    pub wave32: bool,
    pub wave64: bool,
    pub launch: DispatchLimits,
    pub mapped_host_reads: bool,
}
